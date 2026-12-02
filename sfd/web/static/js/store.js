// What the page knows, in one place, and the one way of asking for it to be redrawn.
//
// The server is the source of truth and sends snapshots; this module keeps the latest of
// each and works out what the page needs from them — the folder tree with its counts, which
// models are in a folder, where a download is going to land.

import { put } from "./api.js";
import { debounce } from "./util.js";

export const state = {
  settings: {},
  roots: [],
  folders: [],
  hidden: [],
  sep: "\\",
  syncedAt: null,
  models: new Map(),
  tasks: new Map(),
  jobs: { current: null, queued: [] },
  moving: null,
  // The check for newer versions under way — how far it has got — or null.
  updateCheck: null,
  // Samples being saved for good, while a run of them is under way.
  samplesRun: null,
  // Services that asked for a pause, by name: when it ends, in ms since the epoch.
  slowDown: {},
  // Which list the middle pane shows. `folder` carries a root and a place inside it.
  view: { kind: "folder", root: 0, relative: "" },
  search: "",
  // Selection keys: `m12` a model, `t5` a download or a history entry, `c3` a cleanup item.
  selection: new Set(),
  anchor: null,
  focus: null,
  expanded: new Set(),
  sort: { key: "name", dir: 1 },
  deep: true,
  details: new Map(),
  revealed: new Set(),
  prefs: {},
  cleanup: null,
  duplicates: null,
  // Which copy to keep in each set of duplicates, by the set's key, when it is not the one
  // the library suggests.
  keepers: new Map(),
  // Favorites first, then the collections a person made, in sidebar order. Each model lists
  // the ids of the ones it is in, so what is in which is worked out here from the models.
  collections: [],
  // Searches of Civitai kept as presets, the authors hidden from them, and what the filters
  // offer — Civitai's list of base models, asked for the first time a search is opened.
  civitai: { presets: [], hidden: [], options: null, loaded: false },
};

// --- redrawing ------------------------------------------------------------------------

const renderers = new Map();
const dirty = new Set();
let frame = 0;
let fallback = 0;

export function onRender(region, fn) { renderers.set(region, fn); }

// Everything that changes something on screen asks for the regions it touched, and they
// are redrawn once, on the next frame — a burst of forty events is one redraw, not forty.
// A minimised window draws no frames at all, so a timer stands in for the frame there:
// the page is then current the moment it is shown again, instead of one frame behind.
export function invalidate(...regions) {
  for (const region of regions.length ? regions : renderers.keys()) dirty.add(region);
  if (!frame) {
    frame = requestAnimationFrame(flush);
    fallback = setTimeout(flush, 150);
  }
}

function flush() {
  cancelAnimationFrame(frame);
  clearTimeout(fallback);
  frame = 0;
  fallback = 0;
  const regions = [...dirty];
  dirty.clear();
  if (regions.includes("tree") || regions.includes("list")) rebuildTree();
  for (const region of ["tree", "list", "inspector", "status", "header"]) {
    if (!regions.includes(region)) continue;
    const fn = renderers.get(region);
    try { fn && fn(); } catch (error) { console.error(region, error); }
  }
}

// --- remembering how the window was left ---------------------------------------------

let pendingPrefs = {};
const savePrefs = debounce(() => {
  const patch = pendingPrefs;
  pendingPrefs = {};
  put("/api/ui", { prefs: patch }).catch(() => {});
}, 800);

export function remember(patch) {
  Object.assign(state.prefs, patch);
  Object.assign(pendingPrefs, patch);
  savePrefs();
}

// On the way out, whatever is still waiting goes with `keepalive`, which lets the request
// outlive the page that made it.
export function flushPrefs() {
  if (!Object.keys(pendingPrefs).length) return;
  const patch = pendingPrefs;
  pendingPrefs = {};
  try {
    fetch("/api/ui", {
      method: "PUT", keepalive: true, headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prefs: patch }),
    });
  } catch { /* the window is closing either way */ }
}

// --- where things are -----------------------------------------------------------------

// The server says how its file system compares paths; the page compares them the same way,
// so a download's destination can be matched to a folder of the tree.
export function pathKey(path) {
  const text = String(path || "");
  return state.sep === "\\" ? text.replace(/\//g, "\\").toLowerCase() : text;
}

export function placementOf(path) {
  const key = pathKey(path);
  let best = null;
  for (const root of state.roots) {
    const base = root.key.replace(/[\\/]+$/, "");
    if (key.startsWith(base + state.sep) && (!best || base.length > best.base.length)) {
      best = { index: root.index, base };
    }
  }
  if (!best) return { root: null, relative: "" };
  const rest = String(path).slice(best.base.length + 1).replace(/\\/g, "/");
  const parts = rest.split("/");
  parts.pop();
  return { root: best.index, relative: parts.join("/") };
}

export const nodeKey = (root, relative) => `${root}:${relative}`;

// --- the tree ---------------------------------------------------------------------------

export const tree = { nodes: new Map(), roots: [], outside: { count: 0, size: 0, missing: 0 } };

function node(root, relative) {
  const key = nodeKey(root, relative);
  let found = tree.nodes.get(key);
  if (!found) {
    found = {
      key, root, relative,
      name: relative ? relative.split("/").pop() : "",
      children: [], exists: true, count: 0, size: 0, missing: 0, downloading: 0,
    };
    tree.nodes.set(key, found);
    if (relative) {
      const parent = node(root, relative.split("/").slice(0, -1).join("/"));
      parent.children.push(found);
    }
  }
  return found;
}

export function rebuildTree() {
  tree.nodes = new Map();
  tree.outside = { count: 0, size: 0, missing: 0 };
  tree.roots = state.roots.map((root) => {
    const top = node(root.index, "");
    top.name = root.name;
    top.exists = root.exists;
    return top;
  });
  for (const folder of state.folders) {
    if (folder.root >= state.roots.length) continue;
    node(folder.root, folder.relative).exists = folder.exists;
  }
  const add = (root, relative, size, missing, downloading) => {
    const parts = relative ? relative.split("/") : [];
    for (let depth = parts.length; depth >= 0; depth--) {
      const at = node(root, parts.slice(0, depth).join("/"));
      if (downloading) at.downloading += 1;
      else if (missing) at.missing += 1;
      else { at.count += 1; at.size += size || 0; }
    }
  };
  for (const model of state.models.values()) {
    if (model.root === null || model.root === undefined || model.root >= state.roots.length) {
      if (model.state === "missing") tree.outside.missing += 1;
      else { tree.outside.count += 1; tree.outside.size += model.size || 0; }
      continue;
    }
    add(model.root, model.relative, model.size, model.state === "missing", false);
  }
  for (const task of state.tasks.values()) {
    if (task.state === "done" || !task.dest) continue;
    const place = placementOf(task.dest);
    if (place.root !== null) add(place.root, place.relative, 0, false, true);
  }
  for (const item of tree.nodes.values()) {
    item.children.sort((a, b) => a.name.localeCompare(b.name, undefined, { sensitivity: "base" }));
  }
}

// --- lists ---------------------------------------------------------------------------------

export function modelsIn(root, relative, deep = state.deep) {
  const found = [];
  const prefix = relative ? `${relative}/` : "";
  for (const model of state.models.values()) {
    if (root === "outside") {
      if (model.root === null || model.root === undefined) found.push(model);
      continue;
    }
    if (model.root !== root) continue;
    if (model.relative === relative || (deep && (relative === "" || model.relative.startsWith(prefix)))) {
      found.push(model);
    }
  }
  return found;
}

export function downloadsIn(root, relative, deep = state.deep) {
  const prefix = relative ? `${relative}/` : "";
  return [...state.tasks.values()].filter((task) => {
    if (task.state === "done" || !task.dest) return false;
    const place = placementOf(task.dest);
    if (root === "outside") return place.root === null;
    if (place.root !== root) return false;
    return place.relative === relative || (deep && (relative === "" || place.relative.startsWith(prefix)));
  });
}

export const activeTasks = () => [...state.tasks.values()].filter((t) => !t.archived);
export const missingModels = () => [...state.models.values()].filter((m) => m.state === "missing");
export const unidentifiedModels = () => [...state.models.values()].filter(
  (m) => m.origin === "found" && !m.identified && m.state === "present");

// --- collections ----------------------------------------------------------------------------

export const collectionOf = (id) => state.collections.find((c) => c.id === id) || null;
export const favoritesId = () => state.collections.find((c) => c.favorites)?.id ?? null;
export const inCollection = (model, id) => (model.collections || []).includes(id);
export const isFavorite = (model) => {
  const id = favoritesId();
  return id !== null && inCollection(model, id);
};
export const modelsInCollection = (id) => [...state.models.values()].filter((m) => inCollection(m, id));

// --- newer versions -------------------------------------------------------------------------

// Every Civitai version the library has on disk. A newer version stops being one to fetch
// the moment it lands here, long before anything is asked of Civitai again. Worked out once
// per redraw however many rows ask — kept until the task drawing them is over.
let hereNow = null;
export function versionsHere() {
  if (hereNow) return hereNow;
  hereNow = new Set();
  for (const m of state.models.values()) if (m.state === "present" && m.version_id) hereNow.add(m.version_id);
  queueMicrotask(() => { hereNow = null; });
  return hereNow;
}

// Where a model stands as the last check left it, and as the library is now: "update",
// "other", "gone", "error" — or null for nothing to say.
export function standingOf(model, here = versionsHere()) {
  const record = model.update;
  if (!record || model.state !== "present") return null;
  if (record.status === "update") return here.has(record.update?.id) ? null : "update";
  if (record.status === "other") {
    return record.skipped || (record.others || []).some((o) => !here.has(o.id)) ? "other" : null;
  }
  return record.status === "gone" || record.status === "error" ? record.status : null;
}

// The Updates view, worked out from the models: updates by the version they update to, the
// other new versions by the model's page, the gone and the unanswered by what was said.
export function updateGroups() {
  const here = versionsHere();
  const sections = { update: new Map(), other: new Map(), gone: new Map(), error: new Map() };
  for (const model of state.models.values()) {
    const standing = standingOf(model, here);
    if (!standing) continue;
    const record = model.update;
    const key = standing === "update" ? record.group
      : standing === "other" ? record.family
        : `${standing}:${record.error || ""}`;
    const groups = sections[standing];
    if (!groups.has(key)) groups.set(key, { key, kind: standing, models: [], record });
    groups.get(key).models.push(model);
  }
  for (const group of sections.other.values()) {
    const seen = new Map();
    for (const model of group.models) {
      for (const other of model.update.others || []) if (!here.has(other.id)) seen.set(other.id, other);
    }
    group.others = [...seen.values()];
    // A record keeps the first few names of a long collection and counts the rest.
    const counted = Math.max(0, ...group.models.map((m) => m.update.others_count || 0));
    group.more = Math.max(0, counted - group.others.length);
    group.skipped = group.models.map((m) => m.update.skipped).find(Boolean) || null;
  }
  const byName = (a, b) => groupTitle(a).localeCompare(groupTitle(b), undefined, { sensitivity: "base" });
  const newest = (g) => Date.parse(g.record.update?.published_at || "") || 0;
  return {
    updates: [...sections.update.values()].sort((a, b) => newest(b) - newest(a) || byName(a, b)),
    others: [...sections.other.values()].sort(byName),
    gone: [...sections.gone.values()].sort(byName),
    failed: [...sections.error.values()].sort(byName),
  };
}

export function groupTitle(group) {
  const model = group.models[0];
  return (model && (model.title || model.filename)) || "";
}

export function selectedModels() {
  return [...state.selection].filter((k) => k[0] === "m")
    .map((k) => state.models.get(Number(k.slice(1)))).filter(Boolean);
}

export function select(keys, { anchor = null, focus = null } = {}) {
  state.selection = new Set(keys);
  state.anchor = anchor ?? (keys.length ? keys[keys.length - 1] : null);
  state.focus = focus ?? state.anchor;
  invalidate("list", "inspector");
}

export function upsertTask(task) {
  const known = state.tasks.get(task.id);
  // Snapshots arrive from two places — the event stream and the reply to whatever request
  // just made the change — and they can overtake each other.
  if (known && known.updated_at > task.updated_at) return false;
  state.tasks.set(task.id, { ...known, ...task });
  return true;
}

export function upsertModel(model) {
  state.models.set(model.id, model);
  state.details.delete(model.id);
}

export function removeModel(id) {
  state.models.delete(id);
  state.details.delete(id);
  if (state.selection.delete(`m${id}`)) invalidate("inspector");
}

export const rootLabel = (index) => {
  const root = state.roots[index];
  return root ? root.name : "?";
};

export function folderLabel(root, relative) {
  if (root === "outside") return "Outside library";
  const name = rootLabel(root);
  return relative ? `${name} › ${relative.split("/").join(" › ")}` : name;
}

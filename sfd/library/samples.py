"""Sample pictures kept for good, rather than cached.

The cache in `previews.py` holds whatever the page happened to ask for, at the size it
asked, and may be deleted at any time. A saved sample is the other thing: the picture or
video as its author uploaded it — the prompt and the ComfyUI workflow still inside — in a
folder of its own that nothing here ever clears. It outlives the author taking it down,
and it is there with the network gone.

Saving one also fills the cache with the copies the page asks for (the list's thumbnail,
the inspector's), so a saved library draws without a single request. What the page asks
for that is in neither — the full size in the viewer, say — is answered with the saved
original.

A saved file is named after the URL it came from, like a cached one, and given the
extension of what it turned out to be: the folder can be opened and looked through.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import httpx

from . import previews

# An original can be a 4K PNG or a video of some length: far more than a thumbnail, and
# written to disk as it arrives rather than held in memory.
MAX_BYTES = 200 * 1024 * 1024
# The widths the page draws every sample at — the list's rows and the viewer's strip, the
# inspector's gallery — and the one the inspector draws the first one at.
WIDTHS = (160, 240)
HERO = 640
PART_SUFFIX = ".part"

EXTENSIONS = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/gif": ".gif",
    "image/webp": ".webp",
    "video/mp4": ".mp4",
    "video/webm": ".webm",
}
_KNOWN = tuple(sorted(set(EXTENSIONS.values())))


def source_url(entry: dict[str, Any]) -> str:
    """The upload itself: what is saved, and what the saved file is named after."""
    return previews.original_url(str(entry.get("url") or ""))


def key(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:32]


def saved(directory: Path | str, entry: dict[str, Any]) -> Path | None:
    """Where this sample is saved, or None while it is not."""
    stem = key(source_url(entry))
    for extension in _KNOWN:
        path = Path(directory) / f"{stem}{extension}"
        if path.is_file():
            return path
    return None


def variants(entry: dict[str, Any], index: int) -> list[str]:
    """The copies the page asks the cache for, as the server names them when it is asked.

    A video's are stills, as a picture in a list is. A host that makes no smaller copies
    hands back the URL itself, which is the original, and is answered from the saved one.
    """
    url = str(entry.get("url") or "")
    still = entry.get("type") == "video"
    found: list[str] = []
    for width in WIDTHS + ((HERO,) if index == 0 else ()):
        variant = previews.variant_url(url, width, still=still)
        if variant != url and variant not in found:
            found.append(variant)
    return found


def needed(
    groups: Iterable[list[dict[str, Any]]], directory: Path | str, cache: Path | str
) -> tuple[list[tuple[dict[str, Any], int]], int]:
    """Which samples of these models still need something fetched — each with its place
    in its model's list — and how many are complete already.

    A picture is counted once however many files share it: the quantisations of one
    Civitai version come with the same samples. Each folder is listed once rather than
    asked about file by file: a whole library is tens of thousands of names.
    """
    have = _names(directory)
    stems = {name.split(".", 1)[0] for name in have if not name.endswith(PART_SUFFIX)}
    cached = _names(cache)
    wanted: list[tuple[dict[str, Any], int]] = []
    complete = 0
    seen: set[str] = set()
    for index, entry in ((i, e) for entries in groups for i, e in enumerate(entries)):
        source = source_url(entry)
        if not previews.allowed(source) or source in seen:
            continue
        seen.add(source)
        if key(source) in stems and all(
            previews.cache_path(cache, v).name in cached for v in variants(entry, index)
        ):
            complete += 1
        else:
            wanted.append((entry, index))
    return wanted, complete


def _names(directory: Path | str) -> set[str]:
    try:
        return set(os.listdir(directory))
    except OSError:
        return set()


async def download(url: str, directory: Path | str, client: httpx.AsyncClient) -> Path | None:
    """Save the file at `url`, and answer where — or None when it cannot be had.

    Streamed to a part file and renamed once whole, so a file in the folder is always a
    complete one; what it is is read from its first bytes, never from the URL, which on
    Civitai says `.png` of a JPEG often enough.
    """
    if not previews.allowed(url):
        return None
    folder = Path(directory)
    stem = key(url)
    part = folder / f"{stem}{PART_SUFFIX}"
    head = b""
    total = 0
    try:
        folder.mkdir(parents=True, exist_ok=True)
        async with client.stream("GET", url, follow_redirects=True) as response:
            if response.status_code != 200:
                return None
            kind = (response.headers.get("content-type") or "").split(";")[0].strip().lower()
            if not kind.startswith(("image/", "video/")):
                return None
            with open(part, "wb") as handle:
                async for chunk in response.aiter_bytes():
                    total += len(chunk)
                    if total > MAX_BYTES:
                        break
                    if len(head) < 16:
                        head += chunk[: 16 - len(head)]
                    handle.write(chunk)
        extension = EXTENSIONS.get(previews.sniff(head))
        if total > MAX_BYTES or not total or extension is None:
            _discard(part)
            return None
        target = folder / f"{stem}{extension}"
        os.replace(part, target)
        return target
    except (httpx.HTTPError, OSError):
        _discard(part)
        return None


def _discard(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def usage(directory: Path | str) -> tuple[int, int]:
    """How many samples are saved, and how many bytes they take."""
    count = size = 0
    try:
        with os.scandir(directory) as found:
            for item in found:
                if item.name.endswith(PART_SUFFIX) or not item.is_file():
                    continue
                count += 1
                size += item.stat().st_size
    except OSError:
        pass
    return count, size

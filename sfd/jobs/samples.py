"""Saving the sample pictures of many models, in the background.

One run at a time, which more can be added to while it goes: Save samples pressed on a
folder and then on another, or a download finishing with the setting on, lengthens the run
under way instead of being refused or starting a second. The status bar shows how far it
has got and stops it; a stopped run keeps everything it saved.

Pictures come from Civitai's image CDN, not its API, so they are not paced the way the API
is — but a few at a time, not a library's worth at once.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections import deque
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import httpx

from ..library import previews, samples, workflows
from ..settings import Settings

AT_ONCE = 4


class Stopping(RuntimeError):
    """A run asked to stop is finishing its last pictures; nothing can join it now."""


class SampleSaver:
    def __init__(
        self,
        settings: Settings,
        emit: Callable[[dict[str, Any]], None],
        client: Callable[[], httpx.AsyncClient],
    ) -> None:
        self.settings = settings
        self.emit = emit
        self._client = client
        self._queue: deque[tuple[dict[str, Any], int]] = deque()
        self._queued: set[str] = set()
        self._run: dict[str, Any] | None = None
        self._stop = False
        self._task: asyncio.Task[None] | None = None

    @property
    def directory(self) -> Path:
        return Path((self.settings.samples_dir or "").strip() or "samples")

    @property
    def cache(self) -> Path:
        return Path(self.settings.preview_dir or "previews")

    def saved(self, entry: dict[str, Any]) -> Path | None:
        if entry.get("local") or not entry.get("url"):
            return None
        return samples.saved(self.directory, entry)

    def state(self) -> dict[str, Any] | None:
        run = self._run
        return None if run is None else {**run, "stopping": self._stop}

    def _emit_state(self) -> None:
        self.emit({"type": "samples", **(self.state() or {"running": False})})

    async def add(self, groups: Iterable[list[dict[str, Any]]]) -> dict[str, int]:
        """Queue the samples of each model — a list of its previews each — and answer how
        many pictures that came to, and how many were saved already."""
        groups = list(groups)
        wanted, complete = await asyncio.to_thread(
            samples.needed, groups, self.directory, self.cache
        )
        if self._stop and self._run is not None:
            raise Stopping("the samples being saved are stopping — try again in a moment")
        queued = 0
        for entry, index in wanted:
            source = samples.source_url(entry)
            if source in self._queued:
                continue
            self._queued.add(source)
            self._queue.append((entry, index))
            queued += 1
        if queued:
            if self._run is None:
                self._run = {"running": True, "done": 0, "total": 0, "failed": 0, "bytes": 0}
                self._stop = False
            self._run["total"] += queued
            if self._task is None or self._task.done():
                self._task = asyncio.create_task(self._work(), name="save-samples")
            self._emit_state()
        return {"queued": queued, "saved": complete}

    def stop(self) -> bool:
        """What is being fetched right now is finished; nothing more is started."""
        if self._run is None:
            return False
        self._stop = True
        self._emit_state()
        return True

    async def close(self) -> None:
        self._stop = True
        if self._task is not None and not self._task.done():
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task

    async def _work(self) -> None:
        try:
            # Asked again after every round: what was added while the last pictures of a
            # round were coming in found its workers already gone.
            while self._queue and not self._stop:
                await asyncio.gather(*(self._worker() for _ in range(AT_ONCE)))
        finally:
            run = self._run or {}
            result = {
                "total": run.get("total", 0),
                "done": run.get("done", 0),
                "failed": run.get("failed", 0),
                "bytes": run.get("bytes", 0),
                "stopped": self._stop,
            }
            self._run = None
            self._stop = False
            self._queue.clear()
            self._queued.clear()
            self.emit({"type": "samples", "running": False, "result": result})

    async def _worker(self) -> None:
        while self._queue and not self._stop:
            entry, index = self._queue.popleft()
            try:
                ok = await self._one(entry, index)
            except Exception:  # noqa: BLE001 - one picture is not the run
                ok = False
            run = self._run
            if run is not None:
                run["done"] += 1
                if not ok:
                    run["failed"] += 1
                self._emit_state()

    async def _one(self, entry: dict[str, Any], index: int) -> bool:
        client = self._client()
        source = samples.source_url(entry)
        ok = True
        kept = await asyncio.to_thread(samples.saved, self.directory, entry)
        if kept is None:
            kept = await samples.download(source, self.directory, client)
            if kept is None:
                ok = False
            else:
                # Measured first and added after: `run["bytes"] += await …` reads the total
                # before the wait and loses whatever another picture added during it.
                size = await asyncio.to_thread(_size, kept)
                if self._run is not None:
                    self._run["bytes"] += size
                if entry.get("type") != "video":
                    await asyncio.to_thread(_learn_workflow, self.cache, source, kept)
        for url in samples.variants(entry, index):
            if previews.cache_path(self.cache, url).exists():
                continue
            if await previews.fetch(url, self.cache, client) is None:
                ok = False
        return ok


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _learn_workflow(cache: Path, source: str, path: Path) -> None:
    """What the picture carries, read now that it is on disk, so the viewer does not fetch
    it again to find out. Only an answer from the whole picture is kept."""
    known, _ = workflows.cached(cache, source)
    if known or _size(path) > workflows.MAX_LOCAL:
        return
    workflows.remember(cache, source, workflows.read_file(path))

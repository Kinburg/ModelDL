"""Samples saved for good: the originals in a folder of their own, the page's thumbnails in
the cache, a run in the background with a Stop — and the saved ones shown without asking the
network for anything."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from sfd.jobs.db import Database
from sfd.jobs.samples import SampleSaver
from sfd.library import previews, samples, workflows
from sfd.settings import Settings
from sfd.web.app import create_app
from tests.test_library import done_task, put

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 64
MP4 = b"\x00\x00\x00 ftypisom" + b"\x00" * 64

IMAGE = "https://image.civitai.com/bucket/one/width=450/a.png"
VIDEO = "https://image.civitai.com/bucket/two/transcode=true,width=450/b.mp4"
HUB = "https://huggingface.co/someone/repo/resolve/main/sample.png"


def entry(url: str, kind: str = "image") -> dict:
    return {"url": url, "type": kind}


def cdn(handler_log: list[str] | None = None, *, missing: set[str] = frozenset(), body=None):
    """Civitai's CDN as far as these tests need it: a JPEG for any picture — whatever its
    URL says — a video for the original of one, a 404 for what is gone."""

    def answer(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if handler_log is not None:
            handler_log.append(url)
        if any(gone in url for gone in missing):
            return httpx.Response(404)
        if body is not None:
            return body(request)
        if url.endswith(".mp4") and "original=true" in url:
            return httpx.Response(200, headers={"content-type": "video/mp4"}, content=MP4)
        return httpx.Response(200, headers={"content-type": "image/jpeg"}, content=JPEG)

    return httpx.AsyncClient(transport=httpx.MockTransport(answer))


# --- which files a sample is -------------------------------------------------------------


def test_the_first_sample_gets_the_inspectors_size_as_well():
    assert samples.variants(entry(IMAGE), 0) == [
        previews.variant_url(IMAGE, 160), previews.variant_url(IMAGE, 240),
        previews.variant_url(IMAGE, 640),
    ]
    assert len(samples.variants(entry(IMAGE), 3)) == 2


def test_a_videos_thumbnails_are_stills():
    assert all("anim=false" in url for url in samples.variants(entry(VIDEO, "video"), 0))


def test_a_host_that_makes_no_copies_needs_only_the_original():
    assert samples.variants(entry(HUB), 0) == []


def test_what_is_saved_is_the_upload_not_a_copy():
    assert samples.source_url(entry(IMAGE)) == "https://image.civitai.com/bucket/one/original=true/a.png"


def test_a_picture_shared_by_several_files_is_counted_once(tmp_path: Path):
    shared = [entry(IMAGE), entry(VIDEO, "video")]
    wanted, complete = samples.needed([shared, shared], tmp_path / "samples", tmp_path / "previews")
    assert [e["url"] for e, _ in wanted] == [IMAGE, VIDEO]
    assert complete == 0


def test_a_sample_with_its_original_and_thumbnails_is_complete(tmp_path: Path):
    kept, cache = tmp_path / "samples", tmp_path / "previews"
    kept.mkdir()
    cache.mkdir()
    (kept / f"{samples.key(samples.source_url(entry(IMAGE)))}.jpg").write_bytes(JPEG)
    for url in samples.variants(entry(IMAGE), 1):
        previews.cache_path(cache, url).write_bytes(JPEG)

    assert samples.needed([[entry(VIDEO), entry(IMAGE)]], kept, cache) == ([(entry(VIDEO), 0)], 1)
    # The first one wants the inspector's size too, which is not there.
    assert samples.needed([[entry(IMAGE)]], kept, cache)[1] == 0


# --- fetching one --------------------------------------------------------------------------


async def test_a_saved_file_is_named_after_what_it_is(tmp_path: Path):
    async with cdn() as client:
        path = await samples.download(samples.source_url(entry(IMAGE)), tmp_path, client)
    assert path is not None and path.suffix == ".jpg"
    assert path.read_bytes() == JPEG
    assert samples.saved(tmp_path, entry(IMAGE)) == path
    assert list(tmp_path.iterdir()) == [path]


async def test_a_page_in_place_of_a_picture_is_not_saved(tmp_path: Path):
    page = lambda request: httpx.Response(200, headers={"content-type": "text/html"}, content=b"<html>")  # noqa: E731
    async with cdn(body=page) as client:
        assert await samples.download(IMAGE, tmp_path, client) is None
    assert list(tmp_path.iterdir()) == []


async def test_a_file_over_the_limit_leaves_nothing_behind(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(samples, "MAX_BYTES", 16)
    async with cdn() as client:
        assert await samples.download(IMAGE, tmp_path, client) is None
    assert list(tmp_path.iterdir()) == []


async def test_only_the_services_hosts_are_asked(tmp_path: Path):
    asked: list[str] = []
    async with cdn(asked) as client:
        assert await samples.download("https://127.0.0.1:8188/view?x=1", tmp_path, client) is None
    assert asked == []


# --- the run ---------------------------------------------------------------------------------


@pytest.fixture
def saver(tmp_path: Path):
    settings = Settings(
        samples_dir=str(tmp_path / "samples"),
        preview_dir=str(tmp_path / "previews"),
        _path=str(tmp_path / "settings.json"),
    )
    events: list[dict] = []
    holder: dict[str, httpx.AsyncClient] = {}
    made = SampleSaver(settings, events.append, lambda: holder["client"])
    made.events = events  # type: ignore[attr-defined]
    made.use = lambda client: holder.__setitem__("client", client)  # type: ignore[attr-defined]
    return made


async def _finished(saver: SampleSaver) -> dict:
    await saver._task
    return saver.events[-1]


async def test_a_run_saves_originals_and_thumbnails(saver, tmp_path: Path):
    async with cdn() as client:
        saver.use(client)
        answer = await saver.add([[entry(IMAGE), entry(VIDEO, "video")]])
        assert answer == {"queued": 2, "saved": 0}
        last = await _finished(saver)

    assert last["running"] is False
    assert last["result"] == {"total": 2, "done": 2, "failed": 0, "bytes": len(JPEG) + len(MP4),
                              "stopped": False}
    assert samples.saved(tmp_path / "samples", entry(IMAGE)).suffix == ".jpg"
    assert samples.saved(tmp_path / "samples", entry(VIDEO, "video")).suffix == ".mp4"
    for url in samples.variants(entry(IMAGE), 0) + samples.variants(entry(VIDEO, "video"), 1):
        assert previews.cache_path(tmp_path / "previews", url).is_file()
    # Progress went out on the way.
    assert any(e.get("running") and e["done"] == 1 for e in saver.events)


async def test_what_is_saved_already_is_not_asked_for_again(saver):
    asked: list[str] = []
    async with cdn(asked) as client:
        saver.use(client)
        await saver.add([[entry(IMAGE)]])
        await _finished(saver)
        before = len(asked)

        assert await saver.add([[entry(IMAGE)]]) == {"queued": 0, "saved": 1}
    assert len(asked) == before
    assert saver.state() is None


async def test_a_picture_that_is_gone_is_counted_and_the_rest_saved(saver, tmp_path: Path):
    async with cdn(missing={"/one/"}) as client:
        saver.use(client)
        await saver.add([[entry(IMAGE), entry(VIDEO, "video")]])
        last = await _finished(saver)
    assert last["result"]["failed"] == 1
    assert samples.saved(tmp_path / "samples", entry(VIDEO, "video")) is not None


async def test_more_can_join_a_run_under_way(saver):
    release = asyncio.Event()

    async def slow(request: httpx.Request) -> httpx.Response:
        await release.wait()
        return httpx.Response(200, headers={"content-type": "image/jpeg"}, content=JPEG)

    async with httpx.AsyncClient(transport=httpx.MockTransport(slow)) as client:
        saver.use(client)
        await saver.add([[entry(IMAGE)]])
        other = "https://image.civitai.com/bucket/three/width=450/c.png"
        assert await saver.add([[entry(other), entry(IMAGE)]]) == {"queued": 1, "saved": 0}
        assert saver.state()["total"] == 2
        release.set()
        last = await _finished(saver)
    assert last["result"]["done"] == 2


async def test_a_stopped_run_starts_nothing_more_and_keeps_what_it_saved(saver, tmp_path: Path):
    release = asyncio.Event()
    asking = asyncio.Event()

    async def slow(request: httpx.Request) -> httpx.Response:
        asking.set()
        await release.wait()
        return httpx.Response(200, headers={"content-type": "image/jpeg"}, content=JPEG)

    many = [entry(f"https://image.civitai.com/bucket/{n}/width=450/{n}.png") for n in range(12)]
    async with httpx.AsyncClient(transport=httpx.MockTransport(slow)) as client:
        saver.use(client)
        await saver.add([many])
        await asyncio.wait_for(asking.wait(), 5)
        assert saver.stop() is True
        # Pictures are being fetched: the run is still there, finishing them.
        with pytest.raises(Exception, match="stopping"):
            await saver.add([[entry(IMAGE)]])
        release.set()
        last = await _finished(saver)

    result = last["result"]
    assert result["stopped"] is True
    assert result["done"] < 12
    assert len(list((tmp_path / "samples").iterdir())) == result["done"] - result["failed"]


async def test_what_a_saved_picture_carries_is_known_without_reading_it_again(saver, tmp_path: Path):
    async with cdn() as client:
        saver.use(client)
        await saver.add([[entry(IMAGE)]])
        await _finished(saver)
    known, found = workflows.cached(tmp_path / "previews", samples.source_url(entry(IMAGE)))
    assert known is True and found is None


# --- over HTTP ---------------------------------------------------------------------------------


@pytest.fixture
def client(tmp_path: Path):
    root = tmp_path / "models"
    root.mkdir()
    settings = Settings(
        library_root=str(root),
        download_dir=str(tmp_path / "downloads"),
        preview_dir=str(tmp_path / "previews"),
        samples_dir=str(tmp_path / "samples"),
        concurrent_downloads=1,
        _path=str(tmp_path / "settings.json"),
    )
    database = Database(tmp_path / "queue.db")
    with TestClient(create_app(settings, database), base_url="http://127.0.0.1:7788") as test:
        test.database = database  # type: ignore[attr-defined]
        test.root = root  # type: ignore[attr-defined]
        test.settings = settings  # type: ignore[attr-defined]
        yield test


def _model_with_samples(client) -> dict:
    path = put(client.root / "loras" / "style.safetensors")
    done_task(client.database, path, meta={
        "model_name": "Style", "version_name": "v1", "model_id": 1, "version_id": 1,
        "previews": [entry(IMAGE), entry(VIDEO, "video")],
    })
    client.post("/api/library/rescan")
    return next(m for m in client.get("/api/library").json()["models"] if m["filename"] == "style.safetensors")


def test_a_saved_original_is_shown_without_the_network(client, tmp_path: Path, monkeypatch):
    model = _model_with_samples(client)
    kept = tmp_path / "samples" / f"{samples.key(samples.source_url(entry(IMAGE)))}.png"
    kept.parent.mkdir()
    kept.write_bytes(PNG)

    async def offline(*args, **kwargs):
        raise AssertionError("the network was asked")

    monkeypatch.setattr(previews, "fetch", offline)
    response = client.get(f"/api/models/{model['id']}/preview/0?w=1024")
    assert response.status_code == 200
    assert response.content == PNG
    assert response.headers["content-type"] == "image/png"


def test_a_saved_video_is_no_stand_in_for_its_still(client, tmp_path: Path, monkeypatch):
    model = _model_with_samples(client)
    kept = tmp_path / "samples" / f"{samples.key(samples.source_url(entry(VIDEO, 'video')))}.mp4"
    kept.parent.mkdir()
    kept.write_bytes(MP4)

    async def nothing(*args, **kwargs):
        return None

    monkeypatch.setattr(previews, "fetch", nothing)
    assert client.get(f"/api/models/{model['id']}/preview/1?w=160").status_code == 502
    played = client.get(f"/api/models/{model['id']}/preview/1")
    assert played.status_code == 200 and played.content == MP4


def test_saving_is_answered_with_what_was_queued(client):
    model = _model_with_samples(client)
    bare = put(client.root / "loras" / "bare.safetensors", b"other")
    client.post("/api/library/rescan")
    bare_id = next(m["id"] for m in client.get("/api/library").json()["models"] if m["filename"] == bare.name)
    library = client.app.state.manager.library
    library._client = cdn()

    answer = client.post("/api/samples/save", json={"ids": [model["id"], bare_id]}).json()

    assert answer == {"queued": 2, "saved": 0, "without": 1, "models": 1}
    asyncio.run_coroutine_threadsafe(_wait(library), library._loop).result(10)
    kept = client.get("/api/samples").json()
    assert kept["count"] == 2 and kept["bytes"] == len(JPEG) + len(MP4)
    assert kept["run"] is None


async def _wait(library) -> None:
    if library.samples._task is not None:
        await library.samples._task


def test_nothing_is_saved_while_sample_images_are_off(client):
    model = _model_with_samples(client)
    client.settings.fetch_previews = False
    assert client.post("/api/samples/save", json={"ids": [model["id"]]}).status_code == 409


def test_save_all_takes_every_model(client):
    _model_with_samples(client)
    library = client.app.state.manager.library
    library._client = cdn()
    answer = client.post("/api/samples/save", json={"all": True}).json()
    asyncio.run_coroutine_threadsafe(_wait(library), library._loop).result(10)
    assert answer["models"] == 1 and answer["queued"] == 2


@pytest.mark.parametrize("save, fetch, expected", [(True, True, 1), (False, True, 0), (True, False, 0)])
async def test_a_finished_download_is_saved_only_when_settings_say_so(tmp_path: Path, save, fetch, expected):
    from sfd.jobs.manager import Manager

    settings = Settings(download_dir=str(tmp_path / "d"), save_samples=save, fetch_previews=fetch,
                        auto_start=False, _path=str(tmp_path / "settings.json"))
    database = Database(tmp_path / "queue.db")
    manager = Manager(settings, database)
    asked: list[list[list[dict]]] = []

    async def add(groups):
        asked.append(groups)
        return {"queued": 0, "saved": 0}

    manager.library.samples.add = add  # type: ignore[method-assign]
    with_samples = done_task(database, tmp_path / "a.safetensors",
                             meta={"previews": [entry(IMAGE)]})
    without = done_task(database, tmp_path / "b.safetensors", meta={})

    await manager._keep_samples(with_samples)
    await manager._keep_samples(without)
    database.close()

    assert asked == [[[entry(IMAGE)]]] * expected


def test_the_page_learns_of_a_run_under_way(client):
    assert client.get("/api/library").json()["samples"] is None
    assert client.post("/api/samples/stop").json() == {"stopping": False}

"""Collections: Favorites and named groups of models, kept without moving a file.

What matters is that a model's place in them survives everything the library does to the
model — a walk, a move behind the app's back, a relink — and goes when the model does.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sfd.jobs import db as states
from sfd.jobs.db import Database
from sfd.jobs.library import Library
from sfd.settings import Settings
from sfd.web.app import create_app
from tests.test_library import LORA, done_task, put


@pytest.fixture
def setup(tmp_path: Path):
    root = tmp_path / "models"
    root.mkdir()
    settings = Settings(
        library_root=str(root),
        download_dir=str(tmp_path / "downloads"),
        _path=str(tmp_path / "settings.json"),
    )
    database = Database(tmp_path / "queue.db")
    events: list[dict] = []
    library = Library(settings, database, events.append)
    yield library, root, database, events
    database.close()


@pytest.fixture
def client(tmp_path: Path):
    root = tmp_path / "models"
    root.mkdir()
    settings = Settings(
        library_root=str(root),
        download_dir=str(tmp_path / "downloads"),
        concurrent_downloads=1,
        _path=str(tmp_path / "settings.json"),
    )
    database = Database(tmp_path / "queue.db")
    with TestClient(create_app(settings, database), base_url="http://127.0.0.1:7788") as test:
        test.database = database  # type: ignore[attr-defined]
        test.root = root  # type: ignore[attr-defined]
        yield test


def _models(client) -> dict[str, dict]:
    return {m["filename"]: m for m in client.get("/api/library").json()["models"]}


# --- the database ---------------------------------------------------------------


def test_there_is_always_one_favorites_and_it_comes_first(tmp_path: Path):
    database = Database(tmp_path / "queue.db")
    database.add_collection("Portraits")
    database.close()

    again = Database(tmp_path / "queue.db")
    listed = again.list_collections()
    again.close()

    assert [(c["name"], c["favorites"]) for c in listed] == [("Favorites", True), ("Portraits", False)]


def test_reordering_never_moves_favorites_off_the_top(tmp_path: Path):
    database = Database(tmp_path / "queue.db")
    a = database.add_collection("A")
    b = database.add_collection("B")

    database.reorder_collections([b["id"], a["id"]])

    assert [c["name"] for c in database.list_collections()] == ["Favorites", "B", "A"]
    database.close()


def test_only_models_the_library_has_are_collected(tmp_path: Path):
    database = Database(tmp_path / "queue.db")
    assert database.collect(database.favorites_id(), [404]) == []
    database.close()


# --- what the library does to a model -------------------------------------------


def test_a_found_model_in_a_collection_stays_when_it_goes_missing(setup):
    """A file nobody downloaded or described goes from the library when it disappears —
    unless someone put it in a collection. Then it stays there, grey, like any other."""
    library, root, database, events = setup
    kept = put(root / "loras" / "kept.safetensors", LORA)
    gone = put(root / "loras" / "gone.safetensors", LORA + b"x")
    library.sync()
    model = database.model_at(kept)
    database.collect(database.favorites_id(), [model.id])

    kept.unlink()
    gone.unlink()
    library.sync()

    assert database.get_model(model.id).state == states.MISSING
    assert [m.filename for m in database.list_models()] == ["kept.safetensors"]


def test_a_model_moved_behind_the_apps_back_keeps_its_collections(setup):
    library, root, database, events = setup
    old = put(root / "loras" / "style.safetensors", LORA)
    library.sync()
    model = database.model_at(old)
    favorites = database.favorites_id()
    database.collect(favorites, [model.id])

    old.rename(put(root / "loras" / "sdxl" / "placeholder").parent / "style.safetensors")
    (root / "loras" / "sdxl" / "placeholder").unlink()
    library.sync()

    assert database.get_model(model.id).state == states.PRESENT
    assert database.collections_of(model.id) == [favorites]


def test_relinking_keeps_the_collections_of_both(setup):
    library, root, database, events = setup
    old = put(root / "loras" / "style.safetensors")
    library.sync()
    lost = database.model_at(old)
    library.set_note(lost.id, "keep it")
    old.unlink()
    library.sync()
    new = put(root / "loras" / "copy" / "style.safetensors")
    done_task(database, new)
    library.sync()
    candidate = database.model_at(new)
    if database.get_model(lost.id).state == states.PRESENT:
        pytest.skip("the walk linked them on its own")
    favorites = database.favorites_id()
    portraits = database.add_collection("Portraits")["id"]
    database.collect(favorites, [lost.id])
    database.collect(portraits, [candidate.id])

    library.relink(lost.id, candidate.id)

    assert database.collections_of(lost.id) == sorted([favorites, portraits])
    assert database.collections_of(candidate.id) == []


def test_a_forgotten_model_leaves_its_collections(setup):
    library, root, database, events = setup
    path = put(root / "loras" / "style.safetensors")
    task = done_task(database, path)
    library.sync()
    model = database.model_at(path)
    database.collect(database.favorites_id(), [model.id])
    path.unlink()
    library.sync()

    library.forget(model.id)

    assert database.memberships() == {}
    assert database.list_collections()[0]["count"] == 0
    assert task is not None


# --- the API ------------------------------------------------------------------------


def test_the_page_is_told_what_each_model_is_in(client):
    put(client.root / "loras" / "a.safetensors", LORA)
    put(client.root / "loras" / "b.safetensors", LORA + b"b")
    client.post("/api/library/rescan")
    models = _models(client)
    favorites = client.get("/api/collections").json()["collections"][0]

    answer = client.post(f"/api/collections/{favorites['id']}/models",
                         json={"ids": [models["a.safetensors"]["id"]]}).json()

    assert answer["changed"] == [models["a.safetensors"]["id"]]
    assert answer["collections"][0]["count"] == 1
    body = client.get("/api/library").json()
    after = {m["filename"]: m["collections"] for m in body["models"]}
    assert after == {"a.safetensors": [favorites["id"]], "b.safetensors": []}
    assert body["collections"][0]["favorites"] is True


def test_taking_a_model_out_changes_only_the_collection(client):
    path = put(client.root / "loras" / "a.safetensors", LORA)
    client.post("/api/library/rescan")
    model = _models(client)["a.safetensors"]
    made = client.post("/api/collections", json={"name": "Portraits"}).json()["collection"]
    client.post(f"/api/collections/{made['id']}/models", json={"ids": [model["id"]]})

    answer = client.post(f"/api/collections/{made['id']}/models", json={"ids": [model["id"]], "add": False})

    assert answer.json()["changed"] == [model["id"]]
    assert _models(client)["a.safetensors"]["collections"] == []
    assert path.is_file()


def test_a_deleted_collection_takes_no_model_with_it(client):
    path = put(client.root / "loras" / "a.safetensors", LORA)
    client.post("/api/library/rescan")
    model = _models(client)["a.safetensors"]
    made = client.post("/api/collections", json={"name": "Portraits"}).json()["collection"]
    client.post(f"/api/collections/{made['id']}/models", json={"ids": [model["id"]]})

    answer = client.delete(f"/api/collections/{made['id']}")

    assert [c["name"] for c in answer.json()["collections"]] == ["Favorites"]
    assert _models(client)["a.safetensors"]["collections"] == []
    assert path.is_file()


def test_favorites_is_neither_renamed_nor_deleted(client):
    favorites = client.get("/api/collections").json()["collections"][0]

    assert client.put(f"/api/collections/{favorites['id']}", json={"name": "Best"}).status_code == 409
    assert client.delete(f"/api/collections/{favorites['id']}").status_code == 409


@pytest.mark.parametrize("name, status", [("", 400), ("   ", 400), ("favorites", 409), ("PORTRAITS", 409)])
def test_a_collection_needs_a_name_of_its_own(client, name, status):
    client.post("/api/collections", json={"name": "Portraits"})
    assert client.post("/api/collections", json={"name": name}).status_code == status


def test_renaming_to_its_own_name_in_other_letters_is_allowed(client):
    made = client.post("/api/collections", json={"name": "portraits"}).json()["collection"]
    answer = client.put(f"/api/collections/{made['id']}", json={"name": "  Portraits  "})
    assert answer.status_code == 200
    assert [c["name"] for c in answer.json()["collections"]] == ["Favorites", "Portraits"]


def test_an_unknown_collection_is_a_404(client):
    assert client.post("/api/collections/999/models", json={"ids": [1]}).status_code == 404
    assert client.put("/api/collections/999", json={"name": "x"}).status_code == 404
    assert client.delete("/api/collections/999").status_code == 404

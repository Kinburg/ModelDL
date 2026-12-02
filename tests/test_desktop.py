"""Tests for desktop integration, native dialogs, and utility endpoints."""

from __future__ import annotations

import os
import socket
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from sfd.desktop import JsApi, is_gui_available, open_system_path, pick_system_folder
from sfd.jobs.db import Database
from sfd.settings import Settings
from sfd.web.app import create_app


def test_is_gui_available_says_whether_pywebview_is_installed():
    from sfd import desktop

    assert is_gui_available() is (desktop.webview is not None)


def test_the_desktop_window_is_optional(monkeypatch):
    """pywebview is an extra, not a dependency: a headless or command-line install should
    not have to carry a GUI toolkit, and without it the server still runs in a browser."""
    from sfd import desktop

    monkeypatch.setattr(desktop, "webview", None)
    assert desktop.is_gui_available() is False
    with pytest.raises(RuntimeError, match="pywebview"):
        desktop.launch_desktop(None)


def test_the_page_is_found_inside_a_bundle(tmp_path, monkeypatch):
    """The one path that only breaks in the built exe, where nothing else notices."""
    import sys

    from sfd.web import app as web_app

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)

    bundled = tmp_path / "sfd" / "web" / "static"
    bundled.mkdir(parents=True)
    assert web_app._get_static_dir() == bundled

    # PyInstaller can be told to put the same folder at the root instead.
    import shutil

    shutil.rmtree(tmp_path / "sfd")
    flat = tmp_path / "static"
    flat.mkdir()
    assert web_app._get_static_dir() == flat


def test_the_page_is_found_when_running_from_source(monkeypatch):
    import sys

    from sfd.web import app as web_app

    monkeypatch.delattr(sys, "frozen", raising=False)
    found = web_app._get_static_dir()
    assert (found / "index.html").exists()
    assert (found / "app.js").exists()
    assert (found / "styles.css").exists()


def test_js_api_pick_folder():
    api = JsApi()
    mock_window = MagicMock()
    mock_window.create_file_dialog.return_value = ["F:\\Models"]
    api.set_window(mock_window)

    result = api.pick_folder()
    assert result == "F:\\Models"
    mock_window.create_file_dialog.assert_called_once()


def test_js_api_pick_folder_cancel():
    api = JsApi()
    mock_window = MagicMock()
    mock_window.create_file_dialog.return_value = None
    api.set_window(mock_window)

    result = api.pick_folder()
    assert result is None


def test_open_system_path_nonexistent():
    assert open_system_path("Z:\\NonExistentPath\\FakeFile.bin") is False


def test_open_system_path_existing_dir(tmp_path: Path):
    with patch("os.startfile", create=True) as mock_startfile:
        res = open_system_path(str(tmp_path))
        assert res is True
        mock_startfile.assert_called_once_with(str(tmp_path.resolve()))


def test_a_file_whose_path_has_a_space_is_shown_where_it_is(tmp_path: Path):
    """Given as a list, `/select,<path>` with a space in the path is quoted whole — and
    explorer.exe, which reads its own command line, opens Documents instead. The path is
    quoted on its own, after `/select,`."""
    model = tmp_path / "loras" / "Krea 2" / "Private & Leaked Selfie_v1.safetensors"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"weights")

    with patch("sfd.desktop.platform.system", return_value="Windows"), \
            patch("sfd.desktop.subprocess.Popen") as popen:
        assert open_system_path(str(model)) is True

    popen.assert_called_once_with(f'explorer.exe /select,"{model.resolve()}"')


@pytest.fixture
def client(tmp_path: Path):
    settings = Settings.load(tmp_path / "settings.json")
    database = Database(tmp_path / "queue.db")
    test_client = TestClient(create_app(settings, database), base_url="http://127.0.0.1:7788")
    test_client.database = database  # type: ignore[attr-defined]
    return test_client


def _queued(database: Database, dest: Path):
    return database.add(
        source="https://example.com/model.safetensors",
        provider="direct",
        identity={"provider": "direct", "ref": {"url": "https://example.com/model.safetensors"}},
        filename=dest.name,
        dest=str(dest),
    )


def test_revealing_a_download_takes_the_path_from_the_queue(client, tmp_path: Path):
    """Never from the request: this call hands a string to the shell, and the server has no
    authentication to decide whose string it is."""
    destination = tmp_path / "model.safetensors"
    task = _queued(client.database, destination)

    with patch("sfd.desktop.open_system_path", return_value=True) as mock_open:
        response = client.post(f"/api/tasks/{task.id}/reveal")

    assert response.status_code == 200
    assert response.json() == {"ok": True}
    mock_open.assert_called_once_with(str(destination))


def test_revealing_a_task_that_does_not_exist(client):
    assert client.post("/api/tasks/999/reveal").status_code == 404


def test_the_folder_picker_endpoint(client):
    with patch("sfd.desktop.pick_system_folder", return_value="C:\\SelectedDir") as mock_pick:
        response = client.post("/api/utils/pick-folder", json={"initial": "C:\\"})

    assert response.status_code == 200
    assert response.json() == {"path": "C:\\SelectedDir"}
    mock_pick.assert_called_once_with("C:\\")


def test_the_folder_picker_stays_off_the_event_loop(client):
    """The dialog blocks until someone answers it. Awaiting that on the loop freezes every
    running download for as long as the window is open; a sync handler gets a worker thread.
    """
    import inspect

    route = next(r for r in client.app.routes if getattr(r, "path", "") == "/api/utils/pick-folder")
    assert not inspect.iscoroutinefunction(route.endpoint)


def test_two_dialogs_cannot_open_at_once():
    """Modal to the person at the screen: a second one is not something they can answer."""
    import threading

    from sfd import desktop

    order: list[str] = []

    def slow_dialog(initial_dir: str, window):
        order.append("enter")
        time.sleep(0.05)
        order.append("leave")
        return None

    with patch.object(desktop, "_pick_folder", slow_dialog):
        threads = [
            threading.Thread(target=desktop.pick_system_folder, args=("",)) for _ in range(2)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    assert order == ["enter", "leave", "enter", "leave"]


def test_a_port_we_cannot_have_moves_us_to_another_one():
    """Windows reserves blocks of ports for Hyper-V and WSL at boot, and a bind inside one
    fails outright. The port the person asked for is a preference, not a requirement."""
    from sfd import desktop

    taken, port = desktop.bind_local_port("127.0.0.1", 0)
    try:
        moved, chosen = desktop.bind_local_port("127.0.0.1", port)
        moved.close()
        assert chosen != port
    finally:
        taken.close()


def test_the_search_steps_over_a_whole_reserved_block():
    """The reserved blocks are a hundred ports wide, so the next port up is inside the same
    one. Stepping by a single port would scan the block instead of leaving it."""
    from sfd import desktop

    attempted = []
    real_socket = socket.socket

    class OnlyFarPortsWork(real_socket):
        def bind(self, address):
            attempted.append(address[1])
            if address[1] and address[1] < 8000:
                raise PermissionError(10013, "forbidden by its access permissions")
            return super().bind(address)

    with patch.object(desktop.socket, "socket", OnlyFarPortsWork):
        sock, chosen = desktop.bind_local_port("127.0.0.1", 7788)
    sock.close()

    assert chosen >= 8000
    assert max(attempted) - min(attempted) > 100


def test_no_bindable_port_at_all_is_reported_as_such():
    from sfd import desktop

    real_socket = socket.socket

    class NothingBinds(real_socket):
        def bind(self, address):
            raise PermissionError(10013, "forbidden by its access permissions")

    with patch.object(desktop.socket, "socket", NothingBinds):
        with pytest.raises(RuntimeError, match="could not bind a port"):
            desktop.bind_local_port("127.0.0.1", 7788)


def test_the_window_wears_the_application_icon():
    """From source there is nothing to inherit an icon from, so the file has to be found."""
    from sfd import desktop

    icon = desktop.window_icon()
    assert icon is not None and icon.endswith(".ico")
    assert Path(icon).is_file()


def test_a_missing_icon_leaves_the_choice_to_pywebview(monkeypatch, tmp_path):
    """Inside the built exe the logo is not on disk; pywebview then takes the icon out of
    the executable, which is the same image. Handing it a path that is not there would
    only make it look."""
    from sfd import desktop

    monkeypatch.setattr(desktop, "__file__", str(tmp_path / "desktop.py"))
    assert desktop.window_icon() is None


class _Event:
    """Stands in for a .NET event: `core.ContextMenuRequested += handler`."""

    def __init__(self) -> None:
        self.handlers: list = []

    def __iadd__(self, handler):
        self.handlers.append(handler)
        return self


def _fake_webview():
    from types import SimpleNamespace

    core = SimpleNamespace(
        Settings=SimpleNamespace(AreDefaultContextMenusEnabled=False),
        ContextMenuRequested=_Event(),
    )
    return SimpleNamespace(CoreWebView2=core), SimpleNamespace(IsSuccess=True)


def _fake_edge():
    from types import SimpleNamespace

    class EdgeChrome:
        def on_webview_ready(self, sender, args):
            self.pywebview_ran = True

    return SimpleNamespace(EdgeChrome=EdgeChrome)


def test_a_text_field_gets_its_right_click_menu_back():
    """pywebview ties WebView2's default context menus to debug mode, so a normal run has
    none at all and copy/paste are keyboard-only. The setting is flipped where pywebview
    flips it — on the UI thread, once the WebView2 core exists — without losing the rest of
    what that handler does."""
    from sfd import desktop

    edge = _fake_edge()
    assert desktop.enable_text_context_menus(edge) is True

    chrome = edge.EdgeChrome()
    sender, args = _fake_webview()
    chrome.on_webview_ready(sender, args)

    assert chrome.pywebview_ran is True
    assert sender.CoreWebView2.Settings.AreDefaultContextMenusEnabled is True
    assert desktop.suppress_page_context_menu in sender.CoreWebView2.ContextMenuRequested.handlers


def test_the_right_click_menu_is_the_editing_one_not_the_browsers():
    """Over a text field or a selection the menu is what the right-click was reached for;
    on the page itself it is Edge's own — reload, save as, print — in a window that is not
    a browser."""
    from types import SimpleNamespace

    from sfd import desktop

    def menu_for(**target):
        args = SimpleNamespace(ContextMenuTarget=SimpleNamespace(**target), Handled=False)
        desktop.suppress_page_context_menu(None, args)
        return not args.Handled

    assert menu_for(IsEditable=True, HasSelection=False) is True
    assert menu_for(IsEditable=False, HasSelection=True) is True
    assert menu_for(IsEditable=False, HasSelection=False) is False


def test_a_right_click_we_cannot_read_keeps_the_default_menu():
    """Whatever this is, a menu nobody asked for is a smaller thing than an exception
    thrown back into the UI thread."""
    from types import SimpleNamespace

    from sfd import desktop

    class Unreadable:
        @property
        def ContextMenuTarget(self):
            raise RuntimeError("interop said no")

    desktop.suppress_page_context_menu(None, Unreadable())
    desktop.suppress_page_context_menu(None, SimpleNamespace())


def test_a_webview_that_will_not_answer_still_opens_the_window():
    """The menu is worth a try and nothing more: if the core or the event is not there —
    an older WebView2 runtime has the setting but not the filter — the window opens anyway."""
    from types import SimpleNamespace

    from sfd import desktop

    edge = _fake_edge()
    desktop.enable_text_context_menus(edge)
    chrome = edge.EdgeChrome()

    class NoCore:
        @property
        def CoreWebView2(self):
            raise RuntimeError("initialization raced us")

    chrome.on_webview_ready(NoCore(), SimpleNamespace(IsSuccess=True))
    assert chrome.pywebview_ran is True


def test_the_menu_is_only_wired_once():
    """launch_desktop can run twice in a process — tests do it — and a handler wrapped
    around itself would set the same settings again on every navigation."""
    from sfd import desktop

    edge = _fake_edge()
    assert desktop.enable_text_context_menus(edge) is True
    assert desktop.enable_text_context_menus(edge) is False


def test_no_webview2_interop_leaves_the_window_as_it_was():
    """On a machine where the interop DLLs will not import — or a pywebview that has moved
    on from this handler — there is nothing to patch and nothing to report."""
    from sfd import desktop

    assert desktop.enable_text_context_menus(object()) is False


# --- the folder dialog's starting point ------------------------------------------------


class _PywebviewWindow:
    """Checks `directory` the way pywebview 6 does before it opens anything:
    `os.path.exists(directory)`, which raises on None."""

    def __init__(self, answer):
        self.answer = answer
        self.directories: list = []

    def create_file_dialog(self, dialog_type, directory="", **_):
        os.path.exists(directory)
        self.directories.append(directory)
        return self.answer


@pytest.fixture
def no_fallback_dialogs(monkeypatch):
    """Past the window's own dialog lie Tk and PowerShell, both of which would open a real
    dialog in front of whoever runs the tests. Shut both off: a dialog that falls through
    to them answers None here instead of waiting for a click."""
    from sfd import desktop

    monkeypatch.setitem(sys.modules, "tkinter", None)
    monkeypatch.setattr(desktop.platform, "system", lambda: "Tests")


def test_a_first_run_folder_dialog_opens_in_the_window(no_fallback_dialogs):
    """No library folder yet — every first run — leaves nothing to start in. That used to
    reach pywebview as None, which it cannot check, and the dialog fell through to one
    that opened behind the app: "Add folder" and the sidebar's + did nothing visible."""
    from sfd import desktop

    window = _PywebviewWindow(("D:\\Models",))
    assert desktop._pick_folder("", window) == "D:\\Models"
    assert window.directories == [str(Path.home())]


def test_a_folder_that_is_gone_opens_the_dialog_in_the_nearest_one_left(tmp_path, no_fallback_dialogs):
    from sfd import desktop

    window = _PywebviewWindow(("D:\\Models",))
    assert desktop._pick_folder(str(tmp_path / "gone" / "deeper"), window) == "D:\\Models"
    assert window.directories == [str(tmp_path.resolve())]


def test_a_first_run_file_dialog_opens_in_the_window(no_fallback_dialogs):
    from sfd import desktop

    window = _PywebviewWindow(("D:\\Models\\a.safetensors",))
    assert desktop._pick_file("", window) == "D:\\Models\\a.safetensors"
    assert window.directories == [str(Path.home())]


def test_the_powershell_dialogs_open_in_front():
    """Their process has no window, so without an owner above everything Windows puts the
    dialog behind the app — or the browser, in browser mode — where nobody finds it."""
    from sfd import desktop

    commands: list[str] = []

    def run(cmd, **_):
        commands.append(cmd[-1])
        return MagicMock(stdout="")

    with patch.object(desktop.platform, "system", lambda: "Windows"), \
            patch.object(desktop.subprocess, "run", run), \
            patch.object(desktop.threading, "main_thread", lambda: None):
        desktop._pick_folder("", None)
        desktop._pick_file("", None)

    assert len(commands) == 2
    for command in commands:
        assert "TopMost = $true" in command
        assert ".ShowDialog($owner)" in command


# --- the window's size and place ---------------------------------------------------------

SCREEN = (0, 0, 3840, 2088)  # a 4K display's working area, taskbar off the bottom


def test_a_window_goes_back_where_it_was():
    saved = {"x": 300, "y": 200, "width": 2400, "height": 1500, "maximized": False}
    assert desktop_placement(saved, [SCREEN]) == (300, 200, 2400, 1500)


def test_a_window_on_a_second_screen_stays_there():
    saved = {"x": 4000, "y": 100, "width": 1600, "height": 1000}
    assert desktop_placement(saved, [SCREEN, (3840, 0, 2560, 1400)]) == (4000, 100, 1600, 1000)


def test_a_window_on_a_screen_that_is_gone_opens_where_a_new_one_would():
    """Left on a monitor unplugged since: put back there it would be on no screen at all,
    with nothing to grab to drag it back."""
    saved = {"x": -1800, "y": 100, "width": 1600, "height": 1000}
    assert desktop_placement(saved, [SCREEN]) is None


def test_a_window_whose_title_bar_is_off_the_top_is_not_put_back_there():
    saved = {"x": 100, "y": -400, "width": 1600, "height": 1000}
    assert desktop_placement(saved, [SCREEN]) is None


def test_a_window_too_big_for_its_screen_now_is_shrunk_onto_it():
    """Left on a big display, opened on a laptop's."""
    saved = {"x": 300, "y": 200, "width": 3000, "height": 2000}
    assert desktop_placement(saved, [(0, 0, 1920, 1040)]) == (0, 0, 1920, 1040)


def test_a_window_hanging_off_an_edge_is_moved_back_on():
    saved = {"x": 1800, "y": 100, "width": 800, "height": 600}
    assert desktop_placement(saved, [(0, 0, 1920, 1040)]) == (1120, 100, 800, 600)


@pytest.mark.parametrize("saved", [
    None, "1360x860", {}, {"x": 1, "y": 2, "width": "wide", "height": 3},
    {"x": 1, "y": 2, "width": 0, "height": 600},
])
def test_nothing_usable_saved_opens_where_a_new_window_would(saved):
    assert desktop_placement(saved, [SCREEN]) is None


@pytest.mark.skipif(sys.platform != "win32", reason="asks Windows itself")
def test_the_screens_are_asked_of_windows():
    from sfd import desktop

    areas = desktop.work_areas()
    assert areas and all(width > 0 and height > 0 for _x, _y, width, height in areas)


def desktop_placement(saved, areas):
    from sfd import desktop

    return desktop.placement(saved, areas)


def test_a_normal_window_is_remembered_as_it_is():
    from sfd import desktop

    record = desktop.window_record("Normal", (10, 20, 1500, 900), (0, 0, 1, 1), was_maximized=True)
    assert record == {"x": 10, "y": 20, "width": 1500, "height": 900, "maximized": False}


def test_a_maximized_window_keeps_the_size_it_goes_back_to():
    from sfd import desktop

    record = desktop.window_record("Maximized", (-8, -8, 3856, 2104), (10, 20, 1500, 900), False)
    assert record == {"x": 10, "y": 20, "width": 1500, "height": 900, "maximized": True}


@pytest.mark.parametrize("was_maximized", [True, False])
def test_a_window_closed_from_the_taskbar_comes_back_as_it_was_before(was_maximized):
    from sfd import desktop

    record = desktop.window_record("Minimized", (-32000, -32000, 160, 28), (10, 20, 1500, 900), was_maximized)
    assert record == {"x": 10, "y": 20, "width": 1500, "height": 900, "maximized": was_maximized}


def _closing_window(state="Normal", bounds=(10, 20, 1500, 900), restore=None):
    from types import SimpleNamespace

    rect = lambda r: SimpleNamespace(X=r[0], Y=r[1], Width=r[2], Height=r[3])  # noqa: E731
    events = SimpleNamespace(
        before_show=_Event(), maximized=_Event(), restored=_Event(), closing=_Event()
    )
    form = SimpleNamespace(WindowState=state, Bounds=rect(bounds), RestoreBounds=rect(restore or bounds))
    return SimpleNamespace(events=events, native=form)


def test_a_window_minimized_from_maximized_is_remembered_maximized():
    from sfd import desktop

    window = _closing_window("Minimized", (-32000, -32000, 160, 28), (10, 20, 1500, 900))
    memory = desktop.WindowMemory(None)
    memory.attach(window)
    for handler in window.events.maximized.handlers:
        handler()
    for handler in window.events.closing.handlers:
        handler(window)
    assert memory.record == {"x": 10, "y": 20, "width": 1500, "height": 900, "maximized": True}


def _fake_launch(monkeypatch, window):
    from types import SimpleNamespace

    from sfd import desktop

    stopped: list[bool] = []

    class Server:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

        def stop(self):
            stopped.append(True)

        def join(self, timeout=None):
            pass

    def start(**_):
        # The person closes the window.
        for handler in window.events.closing.handlers:
            handler(window)

    monkeypatch.setattr(desktop, "webview", SimpleNamespace(create_window=lambda **_: window, start=start))
    monkeypatch.setattr(desktop, "ServerThread", Server)
    monkeypatch.setattr(desktop, "wait_for_server", lambda *args, **kwargs: True)
    monkeypatch.setattr(desktop, "enable_text_context_menus", lambda: True)
    return stopped


@pytest.mark.skipif(sys.platform != "win32", reason="the window is remembered on Windows only")
def test_how_the_window_was_left_is_handed_back_once_the_server_has_stopped(monkeypatch):
    """Saved after the server is down, so no request is writing the settings at the time."""
    from sfd import desktop

    window = _closing_window("Normal", (10, 20, 1500, 900))
    stopped = _fake_launch(monkeypatch, window)
    seen = []

    assert desktop.launch_desktop(None, on_close=lambda record: seen.append((record, list(stopped)))) == 0
    assert seen == [({"x": 10, "y": 20, "width": 1500, "height": 900, "maximized": False}, [True])]


@pytest.mark.skipif(sys.platform != "win32", reason="the window is remembered on Windows only")
def test_a_window_size_that_cannot_be_saved_does_not_reopen_the_app(monkeypatch):
    """serve.py opens the browser when launch_desktop raises; a closed app must not."""
    from sfd import desktop

    _fake_launch(monkeypatch, _closing_window())

    def broken(record):
        raise OSError("read-only folder")

    assert desktop.launch_desktop(None, on_close=broken) == 0

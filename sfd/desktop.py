"""Native desktop window runner using pywebview (WebView2 on Windows).

Runs the FastAPI / Uvicorn server in a background thread and opens a standalone
desktop window with system integration (native folder pickers, Explorer reveal,
graceful server shutdown on window close).
"""

from __future__ import annotations

import os
import platform
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

try:
    import webview
except ImportError:
    webview = None  # type: ignore[assignment]

import uvicorn
from fastapi import FastAPI


class JsApi:
    """Methods exposed to JavaScript via window.pywebview.api."""

    def __init__(self) -> None:
        self._window: Any = None

    def set_window(self, window: Any) -> None:
        self._window = window

    def pick_folder(self, initial_dir: str = "") -> str | None:
        """Open a native Windows/macOS folder picker dialog."""
        return pick_system_folder(initial_dir, self._window)


# A folder dialog is modal to the person in front of the screen, so two at once is not
# something they can answer. The HTTP endpoint runs in a worker thread and could otherwise
# raise a second one behind the first.
_DIALOG = threading.Lock()


def pick_system_folder(initial_dir: str = "", window: Any = None) -> str | None:
    """Open a native folder picker dialog using pywebview or fallback."""
    with _DIALOG:
        return _pick_folder(initial_dir, window or _open_window())


def pick_system_file(initial_dir: str = "", window: Any = None) -> str | None:
    """Open a native dialog for choosing one model file.

    Behind *Locate…*, for a model that is no longer where the library last saw it. The same
    rule as the folder dialog: the answer comes from the person at the keyboard, through a
    window the operating system put in front of them, and never from the page.
    """
    with _DIALOG:
        return _pick_file(initial_dir, window or _open_window())


def _open_window() -> Any:
    """The app's own window, when the server is running inside one.

    A dialog raised by the server otherwise has no parent: a PowerShell one pops up behind
    the app, and Tk refuses to run off the main thread at all. pywebview marshals the call
    onto its own UI thread, so asking it is safe from a request handler.
    """
    if webview is None:
        return None
    try:
        windows = list(getattr(webview, "windows", []) or [])
    except Exception:  # noqa: BLE001 - no window is the normal answer outside the desktop app
        return None
    return windows[0] if windows else None


MODEL_PATTERNS = ("*.safetensors", "*.sft", "*.ckpt", "*.pt", "*.pth", "*.gguf", "*.bin", "*.onnx")

# An owner for the PowerShell dialogs that stays above every other window. Without one the
# dialog belongs to a process that has no window of its own, and Windows opens it behind
# whatever is in front -- the app, or the browser in browser mode. Nobody sees it, and the
# lock above keeps every later click waiting on it for as long as it sits there.
_PS_OWNER = (
    "$owner = New-Object System.Windows.Forms.Form -Property "
    "@{TopMost = $true; ShowInTaskbar = $false}; "
)


def _start_folder(initial_dir: str) -> str:
    """The folder a dialog opens in: the one asked for, the nearest one above it that still
    exists, or "" when there is nothing to go on -- no library yet, on a first run."""
    folder = Path(initial_dir) if initial_dir else None
    while folder is not None and not folder.exists() and folder.parent != folder:
        folder = folder.parent
    return str(folder.resolve()) if folder is not None and folder.exists() else ""


def _pick_file(initial_dir: str, window: Any) -> str | None:
    init_path = _start_folder(initial_dir)

    if window is not None:
        try:
            result = window.create_file_dialog(
                webview.OPEN_DIALOG,
                directory=init_path or str(Path.home()),
                allow_multiple=False,
                file_types=(f"Model files ({';'.join(MODEL_PATTERNS)})", "All files (*.*)"),
            )
            if result:
                return str(result[0] if isinstance(result, (list, tuple)) else result)
            return None
        except Exception:
            pass

    if threading.current_thread() is threading.main_thread():
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            chosen = filedialog.askopenfilename(
                initialdir=init_path or None,
                filetypes=[("Model files", " ".join(MODEL_PATTERNS)), ("All files", "*.*")],
            )
            root.destroy()
            return str(chosen) if chosen else None
        except Exception:
            pass

    if platform.system() == "Windows":
        try:
            patterns = ";".join(MODEL_PATTERNS)
            safe_init = init_path.replace("'", "''")
            cmd = [
                "powershell",
                "-NoProfile",
                "-Command",
                (
                    "Add-Type -AssemblyName System.Windows.Forms; "
                    + _PS_OWNER +
                    "$f = New-Object System.Windows.Forms.OpenFileDialog; "
                    f"$f.InitialDirectory = '{safe_init}'; "
                    f"$f.Filter = 'Model files|{patterns}|All files|*.*'; "
                    "if ($f.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { "
                    "Write-Output $f.FileName }"
                ),
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                timeout=600,
            )
            out = proc.stdout.strip()
            return out if out and Path(out).is_file() else None
        except Exception:
            pass

    return None


def _pick_folder(initial_dir: str, window: Any) -> str | None:
    init_path = _start_folder(initial_dir)

    # 1. Use pywebview window dialog if available
    if window is not None:
        try:
            # Always a string. pywebview runs `os.path.exists()` on it before anything else,
            # and None makes that raise -- which, caught below, used to send every first run
            # (no library folder yet, so nothing to start in) to the PowerShell dialog, which
            # opened behind the window. "Add folder" did nothing anyone could see.
            result = window.create_file_dialog(
                webview.FOLDER_DIALOG,
                directory=init_path or str(Path.home()),
            )
            if result:
                # pywebview returns a tuple/list of strings
                return str(result[0])
            return None
        except Exception:
            pass

    # 2. Fallback using tkinter if in standard Python. Only from the main thread: Tk owns
    # the thread its root was created on, and the browser-mode endpoint answers from a
    # worker thread, where creating one is a coin flip between working and hanging the
    # request. There the OS dialog below is the one that runs.
    if threading.current_thread() is threading.main_thread():
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            folder = filedialog.askdirectory(initialdir=init_path or None)
            root.destroy()
            return str(folder) if folder else None
        except Exception:
            pass

    # 3. Windows PowerShell FolderBrowserDialog fallback
    if platform.system() == "Windows":
        try:
            # Doubled, because a folder called `Bob's models` would otherwise end the
            # string early and hand the rest of its name to PowerShell as code.
            safe_init = init_path.replace("'", "''")
            cmd = [
                "powershell",
                "-NoProfile",
                "-Command",
                (
                    "Add-Type -AssemblyName System.Windows.Forms; "
                    + _PS_OWNER +
                    "$f = New-Object System.Windows.Forms.FolderBrowserDialog; "
                    f"$f.SelectedPath = '{safe_init}'; "
                    "$f.Description = 'Select Folder'; "
                    "if ($f.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { "
                    "Write-Output $f.SelectedPath }"
                ),
            ]
            # Long enough for a person to find a folder on another drive. Thirty seconds
            # was not, and the answer given after it went nowhere.
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                timeout=600,
            )
            out = proc.stdout.strip()
            return out if out and Path(out).is_dir() else None
        except Exception:
            pass

    return None


def open_system_path(path: str) -> bool:
    """Reveal a file in Explorer or open a directory in the default file manager."""
    try:
        p = Path(path).resolve()
        if not p.exists():
            # If the file doesn't exist, try its parent directory
            if p.parent.exists():
                p = p.parent
            else:
                return False

        system = platform.system()
        if system == "Windows":
            if p.is_file():
                # /select,<path> highlights the file in Explorer. Written out as one line,
                # the path in quotes of its own: given as a list, a path with a space in it
                # — `loras\Krea 2\…` — has the whole `/select,…` quoted for it, which
                # explorer.exe does not parse, and it opens Documents instead. A Windows path
                # cannot hold a quote, so there is nothing inside to escape.
                subprocess.Popen(f'explorer.exe /select,"{p}"')
            else:
                os.startfile(str(p))
            return True
        elif system == "Darwin":  # macOS
            if p.is_file():
                subprocess.Popen(["open", "-R", str(p)])
            else:
                subprocess.Popen(["open", str(p)])
            return True
        else:  # Linux / BSD
            target = str(p.parent if p.is_file() else p)
            subprocess.Popen(["xdg-open", target])
            return True
    except Exception:
        return False


class ServerThread(threading.Thread):
    """Runs Uvicorn in a background thread with clean shutdown support."""

    def __init__(self, app: FastAPI, host: str, port: int, sock: socket.socket | None = None) -> None:
        super().__init__(daemon=True, name="UvicornServerThread")
        config = uvicorn.Config(
            app=app,
            host=host,
            port=port,
            log_level="warning",
            access_log=False,
        )
        self.server = uvicorn.Server(config)
        self._sockets = [sock] if sock is not None else None

    def run(self) -> None:
        self.server.run(sockets=self._sockets)

    def stop(self) -> None:
        self.server.should_exit = True


def bind_local_port(host: str, port: int, tries: int = 12) -> tuple[socket.socket, int]:
    """Claim the listening socket up front, and move off a port we cannot have.

    Uvicorn binds *after* it has run the app's lifespan, so a port it cannot get leaves a
    started-then-stopped app behind and reports only that the server never came up. Doing
    it in this order surfaces the real error instead, before anything has been opened.

    On Windows the port can be unusable through no fault of ours. Hyper-V, WSL and Docker
    reserve blocks of ports at boot -- `netsh interface ipv4 show excludedportrange
    protocol=tcp` lists them -- and binding inside one fails with WinError 10013,
    "forbidden by its access permissions", rather than the "in use" you would expect. The
    blocks move on every reboot, so a port that worked yesterday can be gone today with
    nothing to show for it.

    Those blocks are a hundred ports wide, so the next port up is no escape from one --
    the candidates step over a whole block at a time. Port 0 is the last resort: the OS
    picks, and it never picks a port it has reserved.
    """
    candidates = [port, *(port + 100 * step for step in range(1, tries)), 0]
    first_error: OSError | None = None

    for candidate in candidates:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            # Bound but deliberately not listening: asyncio calls listen() itself when
            # uvicorn hands it the socket. Bind is the step that fails on a taken or
            # reserved port, which is all we need to know here.
            sock.bind((host, candidate))
        except OSError as exc:
            sock.close()
            first_error = first_error or exc
            continue
        return sock, sock.getsockname()[1]

    assert first_error is not None
    raise RuntimeError(f"could not bind a port on {host}: {first_error}") from first_error


def wait_for_server(host: str, port: int, timeout: float = 5.0) -> bool:
    """Wait until the HTTP server is accepting connections."""
    start = time.time()
    while time.time() - start < timeout:
        try:
            with socket.create_connection((host, port), timeout=0.2):
                return True
        except OSError:
            time.sleep(0.05)
    return False


def is_gui_available() -> bool:
    """Check if pywebview is available in the current environment."""
    return webview is not None


def _set_handled(args: Any) -> None:
    """Mark a WebView2 event as answered, whichever way this pythonnet exposes the setter."""
    try:
        args.Handled = True
    except (AttributeError, TypeError):
        args.set_Handled(True)


def suppress_page_context_menu(sender: Any, args: Any) -> None:
    """Let the editing menu through and drop the browser's own.

    Edge's menu for the page itself is a browser's menu -- reload, save as, print, view
    source -- in a window that is not a browser. Over a text field or a selection it is
    instead exactly what a right-click is reached for, so that one is kept.

    Anything unexpected here leaves the default menu alone: a missed right-click is a far
    smaller thing than an exception thrown back into the UI thread.
    """
    try:
        target = args.ContextMenuTarget
        if target.IsEditable or target.HasSelection:
            return
        _set_handled(args)
    except Exception:
        pass


def enable_text_context_menus(edge: Any = None) -> bool:
    """Give the desktop window back its right-click menu: undo, cut, copy, paste, select all.

    pywebview ties WebView2's default context menus to debug mode, so in a normal run a
    right-click anywhere does nothing at all and copy/paste are keyboard-only -- which is
    not where most people look for them. Turning debug on to buy the menu back would also
    open devtools and the status bar, so the setting is flipped on its own instead.

    It has to be flipped where pywebview flips it: in `EdgeChrome.on_webview_ready`, which
    runs on the UI thread and only once the WebView2 core exists. Reaching for the control
    from outside would mean marshalling the call back onto that thread anyway, so this
    wraps the handler rather than racing it.

    Windows only -- WKWebView and WebKitGTK already come with the menu. Returns whether the
    wrap went in; a pywebview that has moved on from this handler, or a machine where the
    WebView2 interop will not import, is simply left as it was.
    """
    if edge is None:
        try:
            # Pulls in pythonnet and the WebView2 interop DLLs. pywebview imports this same
            # module a moment later from webview.start(), so the cost is paid either way.
            from webview.platforms import edgechromium as edge  # type: ignore[no-redef]
        except Exception:
            return False

    original = getattr(getattr(edge, "EdgeChrome", None), "on_webview_ready", None)
    if original is None or getattr(original, "_context_menus", False):
        return False

    def on_webview_ready(self: Any, sender: Any, args: Any) -> None:
        original(self, sender, args)
        try:
            if not args.IsSuccess:
                return
            core = sender.CoreWebView2
            core.Settings.AreDefaultContextMenusEnabled = True
            # Older WebView2 runtimes have the setting but not the event. Losing the filter
            # only means the browser menu shows on the page too, so it is not worth
            # refusing the menu over -- hence one try, with the setting first.
            core.ContextMenuRequested += suppress_page_context_menu
        except Exception:
            pass

    on_webview_ready._context_menus = True  # type: ignore[attr-defined]
    edge.EdgeChrome.on_webview_ready = on_webview_ready
    return True


def window_icon() -> str | None:
    """The .ico for the window's title bar, taskbar button and Alt-Tab entry.

    None is the right answer inside the built exe: the logo is not bundled as a file there,
    and pywebview then takes the icon out of the running executable, which PyInstaller has
    already stamped with this same image. From source there is no such thing to fall back
    on -- without this the window would wear the Python logo.

    Windows wants a real .ico here; this is handed to System.Drawing.Icon, which does not
    read PNG.
    """
    icon = Path(__file__).parent / "logo" / "logo.ico"
    return str(icon) if icon.is_file() else None


def fit_to_screen(width: int, height: int) -> tuple[int, int]:
    """The window's size, shrunk to fit the screen it opens on.

    A laptop's 1366x768 is smaller than the size three panes would like, and a window
    taller than the screen opens with its status bar under the taskbar.
    """
    try:
        screen = webview.screens[0]
        return (
            max(760, min(width, int(screen.width * 0.92))),
            max(540, min(height, int(screen.height * 0.88))),
        )
    except Exception:  # noqa: BLE001 - no screen to ask about is no reason not to open
        return width, height


# --- where the window was left ------------------------------------------------------------

# x, y, width, height, in the window system's own pixels.
Rect = tuple[int, int, int, int]

# How much of the top of a window has to be on a screen for it to count as being there: a
# strip of title bar wide enough to grab and drag it by.
TITLE_BAR = 32
GRIP = 100


def placement(saved: Any, areas: list[Rect]) -> Rect | None:
    """Where a remembered window goes back to, kept on a screen that is still there.

    `saved` is what `window_record` wrote last time and `areas` are the working areas of the
    screens connected now, both in the pixels the window system itself uses. Nothing is
    converted on the way in or out, so a display at 150% gets back exactly the size it gave.

    None means open where a new window would: nothing was saved, what was saved is not a
    window, or its title bar is on no screen any more -- a monitor unplugged since, say --
    and a window put there could not even be dragged back. A window that is merely too big
    for its screen now, or hangs off an edge, is shrunk and moved onto it instead.
    """
    if not isinstance(saved, dict):
        return None
    try:
        x, y, width, height = (int(saved[key]) for key in ("x", "y", "width", "height"))
    except (KeyError, TypeError, ValueError):
        return None
    if width <= 0 or height <= 0:
        return None

    def grip(area: Rect) -> int:
        ax, ay, aw, ah = area
        across = min(x + width, ax + aw) - max(x, ax)
        down = min(y + TITLE_BAR, ay + ah) - max(y, ay)
        return across * down if across >= min(GRIP, width) and down > 0 else 0

    best = max(areas, key=grip, default=None)
    if best is None or grip(best) == 0:
        return None
    ax, ay, aw, ah = best
    width, height = min(width, aw), min(height, ah)
    x = min(max(x, ax), ax + aw - width)
    y = min(max(y, ay), ay + ah - height)
    return x, y, width, height


def window_record(state: str, bounds: Rect, restore: Rect, was_maximized: bool) -> dict[str, Any] | None:
    """What to remember of a window as it closes: the size and place it has when it is
    neither maximized nor minimized, and whether it was maximized.

    Closed maximized, its own bounds are the whole screen, and keeping those would lose the
    size it goes back to when un-maximized; that one is `restore`. Closed minimized -- from
    the taskbar -- it is the same, and whether it was maximized before is `was_maximized`.
    """
    if state == "Normal":
        rect, maximized = bounds, False
    else:
        rect, maximized = restore, state == "Maximized" or (state == "Minimized" and was_maximized)
    x, y, width, height = (int(value) for value in rect)
    if width <= 0 or height <= 0:
        return None
    return {"x": x, "y": y, "width": width, "height": height, "maximized": bool(maximized)}


def _rect(rectangle: Any) -> Rect:
    return int(rectangle.X), int(rectangle.Y), int(rectangle.Width), int(rectangle.Height)


def work_areas() -> list[Rect]:
    """The working area of every screen connected now, in the pixels the form's bounds are in.

    Asked of Windows itself rather than of WinForms' `Screen`, which keeps the first answer
    it gave. pywebview asks it before the process has declared itself DPI-aware, so on a
    display at 150% it goes on reporting two-thirds of the real size -- and a window put
    back inside that was pushed up and in, off where it had been left.
    """
    import ctypes
    from ctypes import wintypes

    class MONITORINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
        ]

    # A user32 of our own, so the argtypes set here touch nobody else's calls.
    user32 = ctypes.WinDLL("user32")
    found_one = ctypes.WINFUNCTYPE(
        wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.LPARAM
    )
    user32.EnumDisplayMonitors.argtypes = [wintypes.HDC, ctypes.POINTER(wintypes.RECT), found_one, wintypes.LPARAM]
    user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(MONITORINFO)]

    areas: list[Rect] = []

    def found(monitor: Any, _dc: Any, _rect: Any, _data: Any) -> bool:
        info = MONITORINFO()
        info.cbSize = ctypes.sizeof(MONITORINFO)
        if user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
            work = info.rcWork
            areas.append((work.left, work.top, work.right - work.left, work.bottom - work.top))
        return True

    user32.EnumDisplayMonitors(None, None, found_one(found), 0)
    return areas


class WindowMemory:
    """Opens the window the way it was left, and notes how it is left this time.

    pywebview has no notion of either, and its own sizes and screens are not in the same
    pixels on a display at anything but 100%, so one cannot be checked against the other.
    This works on the WinForms form underneath instead, and on the screens as Windows
    reports them (`work_areas`), which are in the form's own pixels -- so Windows only.
    Both handlers run on the UI thread: `before_show` once the form exists and before it is
    shown, `closing` while it still has its last size.
    """

    def __init__(self, saved: Any) -> None:
        self.saved = saved if isinstance(saved, dict) else None
        self.record: dict[str, Any] | None = None
        self._maximized = bool(self.saved and self.saved.get("maximized"))

    def attach(self, window: Any) -> None:
        window.events.before_show += self._restore
        window.events.maximized += self._on_maximized
        window.events.restored += self._on_restored
        window.events.closing += self._note

    def _on_maximized(self) -> None:
        self._maximized = True

    def _on_restored(self) -> None:
        # Back to normal from maximized or from minimized. A window minimized while
        # maximized comes back maximized, and that raises `maximized` again instead.
        self._maximized = False

    def _restore(self, window: Any) -> None:
        if self.saved is None:
            return
        try:
            # Already loaded: pywebview's WinForms backend imported both to build the form.
            import System.Windows.Forms as WinForms  # type: ignore[import-not-found]
            from System.Drawing import Rectangle  # type: ignore[import-not-found]

            form = window.native
            spot = placement(self.saved, work_areas())
            if spot is None:
                return
            form.StartPosition = WinForms.FormStartPosition.Manual
            form.Bounds = Rectangle(*spot)
            if self.saved.get("maximized"):
                form.WindowState = WinForms.FormWindowState.Maximized
        except Exception:  # noqa: BLE001 - opening where a new window would is fine too
            pass

    def _note(self, window: Any) -> None:
        try:
            form = window.native
            self.record = window_record(
                str(form.WindowState), _rect(form.Bounds), _rect(form.RestoreBounds), self._maximized
            )
        except Exception:  # noqa: BLE001 - nothing new to remember; the last one stands
            pass


def launch_desktop(
    app: FastAPI,
    host: str = "127.0.0.1",
    port: int = 7788,
    # Three panes side by side: the tree, the list and the details each want a width of
    # their own, and the list is the one that suffers when the window is narrow.
    width: int = 1360,
    height: int = 860,
    debug: bool = False,
    sock: socket.socket | None = None,
    window_state: Any = None,
    on_close: Callable[[dict[str, Any]], None] | None = None,
) -> int:
    """Launch the FastAPI server and open the native pywebview desktop window.

    `window_state` is how the window was left last time, as `on_close` was handed it then;
    `on_close` gets this run's once the window is closed and the server has stopped, so
    nothing else is writing the settings by then.
    """
    if not is_gui_available():
        raise RuntimeError(
            "pywebview is not installed. Install it with: pip install pywebview"
        )

    server_thread = ServerThread(app, host=host, port=port, sock=sock)
    server_thread.start()

    if not wait_for_server(host, port):
        server_thread.stop()
        raise RuntimeError(f"Server failed to start on {host}:{port}")

    url = f"http://{host}:{port}"
    api = JsApi()
    width, height = fit_to_screen(width, height)

    # Create native standalone window
    window = webview.create_window(
        title="ModelDL",
        url=url,
        width=width,
        height=height,
        min_size=(760, 540),
        js_api=api,
        background_color="#14161a",  # Match dark theme to avoid white flash
        text_select=True,
    )
    api.set_window(window)
    memory = WindowMemory(window_state)

    try:
        # On Windows, EdgeChromium (WebView2) provides full modern web support
        gui = "edgechromium" if sys.platform == "win32" else None
        if gui == "edgechromium":
            memory.attach(window)
        if gui == "edgechromium" and not debug:
            # In debug the menu is already there, and there it is the whole browser one,
            # Inspect included -- which is the point of debug and not ours to trim.
            enable_text_context_menus()
        webview.start(debug=debug, gui=gui, icon=window_icon())
    finally:
        # Window closed by user -> cleanly shutdown backend server
        server_thread.stop()
        server_thread.join(timeout=3.0)

    if on_close is not None and memory.record is not None:
        try:
            on_close(memory.record)
        except Exception:  # noqa: BLE001 - the app has closed; this must not reopen it in a browser
            pass
    return 0

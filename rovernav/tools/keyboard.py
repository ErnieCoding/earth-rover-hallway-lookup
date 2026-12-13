import os
import sys
import time
import curses
import requests
from threading import Condition, Lock, Thread


DEFAULT_BASE_URL = os.getenv("SDK_URL", "http://127.0.0.1:8000")
CONTROL_URL = f"{DEFAULT_BASE_URL}/control"
SDK_URL = f"{DEFAULT_BASE_URL}/sdk"

# "auto" (default), "pynput" (global hook) or "window" (focused Tk window)
KEYBOARD_INPUT = os.getenv("KEYBOARD_INPUT", "auto").lower()


def clamp(value: float, min_value: float = -1.0, max_value: float = 1.0) -> float:
    return max(min_value, min(max_value, value))


def initialize_sdk_session() -> None:
    try:
        # Trigger the SDK page once to ensure backend RTM session is ready
        requests.get(SDK_URL, timeout=5)
    except Exception:
        # Non-fatal if this fails; /control path will also lazy-init
        pass


def calculate_target_from_keys(pressed_keys: set[str]) -> tuple[float, float]:
    linear = 0.0
    angular = 0.0
    if "w" in pressed_keys:
        linear += 1.0
    if "s" in pressed_keys:
        linear -= 1.0
    if "a" in pressed_keys:
        angular += 1.0
    if "d" in pressed_keys:
        angular -= 1.0

    if linear != 0.0 and angular != 0.0:
        factor = 2 ** -0.5
        linear *= factor
        angular *= factor

    return linear, angular


def lerp(start: float, end: float, t: float) -> float:
    return start + (end - start) * t


def approach(current: float, target: float, smoothing: float) -> float:
    # Ease in when speeding up, but slow down or stop immediately
    if 0.0 <= target <= current or current <= target <= 0.0:
        return target
    return lerp(current, target, smoothing)


def send_command(linear: float, angular: float) -> tuple[bool, str]:
    try:
        payload = {"command": {"linear": float(linear), "angular": float(angular)}}
        response = requests.post(CONTROL_URL, json=payload, timeout=2)
        if response.ok:
            return True, "ok"
        return False, f"http {response.status_code}"
    except Exception as exc:
        return False, str(exc)


class CommandSender:
    """Sends commands from a background thread so a slow /control reply never delays key handling.

    Commands are never queued: a newer command replaces one that has not been sent yet,
    so the robot always gets the latest command and a stop is sent as soon as possible.
    """

    def __init__(self) -> None:
        self._cond = Condition()
        self._pending: tuple[float, float] | None = None
        self._running = True
        self.last_result = "-"
        self._thread = Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, command: tuple[float, float]) -> None:
        with self._cond:
            self._pending = command
            self._cond.notify()

    def _run(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and self._running:
                    self._cond.wait()
                if not self._running:
                    return
                command, self._pending = self._pending, None

            start = time.monotonic()
            # Looked up at call time so exploration.py's logging wrapper still applies
            ok, msg = send_command(*command)
            elapsed_ms = (time.monotonic() - start) * 1000
            self.last_result = f"ok ({elapsed_ms:.0f} ms)" if ok else f"err: {msg}"

            if not ok:
                # Retry the failed command (e.g. a stop) unless a newer one has arrived
                with self._cond:
                    if self._pending is None:
                        self._pending = command
                time.sleep(0.05)

    def stop(self, final_command: tuple[float, float] | None = None) -> None:
        with self._cond:
            self._running = False
            self._cond.notify()
        self._thread.join(timeout=2.5)
        if final_command is not None:
            send_command(*final_command)


class PynputKeyInput:
    """Global keyboard listener for simultaneous keys (macOS, Windows, Linux on X11)."""

    name = "pynput"

    def __init__(self) -> None:
        from pynput import keyboard  # type: ignore

        self._kb = keyboard
        self._held: set[str] = set()
        self._lock = Lock()
        self.quit_requested = False
        self._listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
        self._listener.daemon = True
        self._listener.start()

    def _normalize_key(self, k) -> str | None:
        try:
            if isinstance(k, self._kb.KeyCode) and k.char:
                return k.char.lower()
            if k == self._kb.Key.esc:
                return "esc"
            if k == self._kb.Key.space:
                return "space"
        except Exception:
            return None
        return None

    def _on_press(self, k) -> None:
        name = self._normalize_key(k)
        if name is None:
            return
        if name in ("q", "esc"):
            self.quit_requested = True
            return
        with self._lock:
            self._held.add(name)

    def _on_release(self, k) -> None:
        name = self._normalize_key(k)
        if name is None:
            return
        with self._lock:
            self._held.discard(name)

    def poll(self) -> set[str]:
        with self._lock:
            return set(self._held)

    def take_speed_steps(self) -> int:
        # +/- are read from the curses terminal instead
        return 0

    def stop(self) -> None:
        try:
            self._listener.stop()
        except Exception:
            pass


class WindowKeyInput:
    """Small Tk window that captures keys while it has focus.

    Used on Wayland, where pynput's X11 hook never sees keystrokes sent to
    native Wayland windows such as the terminal.
    """

    name = "window (keep it focused)"
    # X11 autorepeat emits release+press pairs while a key is held; ignore those
    release_grace_s = 0.03

    def __init__(self) -> None:
        import tkinter as tk

        self._held: set[str] = set()
        self._released_at: dict[str, float] = {}
        self._speed_steps = 0
        self.quit_requested = False

        self._root = tk.Tk()
        # With an input method (e.g. IBus) every key event round-trips through it and Tk handles
        # only one per update(); held-key autorepeat then piles up and keeps the robot driving
        # for seconds after release. Driving keys don't need an input method.
        self._root.tk.call("tk", "useinputmethods", "0")
        self._root.title("Earth Rover keyboard control")
        tk.Label(
            self._root,
            text="Keep this window focused to drive\n\nW/A/S/D drive   Space stop   +/- speed   Q/Esc quit",
            padx=32,
            pady=32,
        ).pack()
        self._root.bind("<KeyPress>", self._on_press)
        self._root.bind("<KeyRelease>", self._on_release)
        # Releases are not seen once focus moves away, so stop rather than keep driving
        self._root.bind("<FocusOut>", self._on_focus_out)
        self._root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._root.update()
        self._root.focus_force()

    @staticmethod
    def _normalize_key(event) -> str | None:
        keysym = event.keysym.lower()
        if keysym in ("w", "a", "s", "d", "space", "q", "escape"):
            return keysym
        if keysym in ("plus", "equal", "kp_add"):
            return "+"
        if keysym in ("minus", "underscore", "kp_subtract"):
            return "-"
        return None

    def _on_press(self, event) -> None:
        name = self._normalize_key(event)
        if name in ("q", "escape"):
            self.quit_requested = True
        elif name == "+":
            self._speed_steps += 1
        elif name == "-":
            self._speed_steps -= 1
        elif name is not None:
            self._released_at.pop(name, None)
            self._held.add(name)

    def _on_release(self, event) -> None:
        name = self._normalize_key(event)
        if name in self._held:
            self._released_at[name] = time.monotonic()

    def _on_focus_out(self, _event) -> None:
        self._held.clear()
        self._released_at.clear()

    def _on_close(self) -> None:
        self.quit_requested = True

    def poll(self) -> set[str]:
        try:
            self._root.update()
        except Exception:
            # Window was destroyed
            self.quit_requested = True
            return set()

        now = time.monotonic()
        for name, released_at in list(self._released_at.items()):
            if now - released_at >= self.release_grace_s:
                self._held.discard(name)
                del self._released_at[name]
        return set(self._held)

    def take_speed_steps(self) -> int:
        steps, self._speed_steps = self._speed_steps, 0
        return steps

    def stop(self) -> None:
        try:
            self._root.destroy()
        except Exception:
            pass


def create_key_input():
    mode = KEYBOARD_INPUT
    if mode == "auto":
        on_wayland = sys.platform.startswith("linux") and (
            os.getenv("XDG_SESSION_TYPE") == "wayland" or bool(os.getenv("WAYLAND_DISPLAY"))
        )
        mode = "window" if on_wayland else "pynput"
    if mode == "window":
        return WindowKeyInput()
    return PynputKeyInput()


def draw_ui(stdscr, status: dict) -> None:
    stdscr.erase()
    stdscr.addstr(0, 0, "Earth Rovers SDK - Keyboard Control (W/A/S/D to drive, Space to stop, +/- speed, Q to quit)")
    stdscr.addstr(2, 0, f"Base URL: {DEFAULT_BASE_URL}")
    stdscr.addstr(3, 0, f"Tick: {status['tick_ms']} ms, Smoothing: {int(status['smoothing']*100)}%  MaxSpeed: {status['max_speed']:.2f}  Input: {status['input_mode']}")
    stdscr.addstr(5, 0, f"Target linear: {status['target_linear']:+.2f}   Target angular: {status['target_angular']:+.2f}")
    stdscr.addstr(6, 0, f"Actual linear: {status['current_linear']:+.2f}   Actual angular: {status['current_angular']:+.2f}")
    stdscr.addstr(8, 0, f"Last send: {status['last_send_result']} at {status['last_send_time']:.2f}s")
    stdscr.addstr(10, 0, f"Active keys: {' '.join(sorted(status['pressed'])) or '-'}")
    stdscr.refresh()


def main(stdscr) -> None:
    curses.curs_set(0)
    stdscr.nodelay(True)
    stdscr.timeout(0)

    initialize_sdk_session()

    update_interval_s = 0.05  # 20 Hz
    smoothing = 0.5  # 0..1
    max_speed = 0.5  # scales target output
    min_drive_s = 0.3  # a brief tap still drives this long; ~0.15 s of commands doesn't move the robot

    pressed_keys: set[str] = set()
    drive_keys: set[str] = set()
    drive_until = 0.0

    key_input = create_key_input()
    sender = CommandSender()
    current_linear = 0.0
    current_angular = 0.0
    target_linear = 0.0
    target_angular = 0.0
    last_send_time = 0.0
    last_command = (0.0, 0.0)
    start_time = time.time()

    while True:
        tick_start = time.monotonic()

        # Read held keys snapshot from the input backend
        snapshot = key_input.poll()

        if key_input.quit_requested:
            key_input.stop()
            # Make sure the robot is not left driving on the last command
            sender.stop(final_command=(0.0, 0.0))
            return

        pressed_keys = {k for k in ("w", "a", "s", "d") if k in snapshot}

        # Keep a brief tap driving until min_drive_s has passed; longer holds stop on release
        if pressed_keys:
            if not drive_keys:
                drive_until = tick_start + min_drive_s
            drive_keys = pressed_keys
        elif tick_start < drive_until:
            pressed_keys = set(drive_keys)
        else:
            drive_keys = set()

        # Space = immediate stop while held
        if "space" in snapshot:
            pressed_keys.clear()
            drive_until = 0.0
            target_linear = 0.0
            target_angular = 0.0

        max_speed = clamp(max_speed + 0.05 * key_input.take_speed_steps(), 0.05, 1.0)

        # Drain any pending curses input for speed/backspace/quit
        key = stdscr.getch()
        while key != -1:
            try:
                if key in (ord("+"), ord("=")):
                    max_speed = clamp(max_speed + 0.05, 0.05, 1.0)
                elif key in (ord("-"), ord("_")):
                    max_speed = clamp(max_speed - 0.05, 0.05, 1.0)
                elif key == curses.KEY_BACKSPACE:
                    pressed_keys.clear()
                elif key in (ord("q"), ord("Q")):
                    key_input.quit_requested = True
            finally:
                key = stdscr.getch()

        # Derive targets from active keys
        t_linear, t_angular = calculate_target_from_keys(pressed_keys)
        target_linear = t_linear * max_speed
        target_angular = t_angular * max_speed

        # Smooth towards targets
        current_linear = approach(current_linear, target_linear, smoothing)
        current_angular = approach(current_angular, target_angular, smoothing)

        # Send every tick while moving, right away on any change (so a stop is sent
        # as an explicit 0), and otherwise once a second
        command = (clamp(current_linear), clamp(current_angular))
        moving = abs(command[0]) > 0.01 or abs(command[1]) > 0.01
        now = time.time() - start_time
        if moving or command != last_command or (now - last_send_time) > 1.0:
            sender.submit(command)
            last_command = command
            last_send_time = now

        status = {
            "tick_ms": int(update_interval_s * 1000),
            "smoothing": smoothing,
            "max_speed": max_speed,
            "target_linear": target_linear,
            "target_angular": target_angular,
            "current_linear": current_linear,
            "current_angular": current_angular,
            "last_send_result": sender.last_result,
            "last_send_time": last_send_time,
            "pressed": pressed_keys,
            "input_mode": key_input.name,
        }

        draw_ui(stdscr, status)
        time.sleep(max(0.0, update_interval_s - (time.monotonic() - tick_start)))


if __name__ == "__main__":
    try:
        curses.wrapper(main)
    except KeyboardInterrupt:
        pass

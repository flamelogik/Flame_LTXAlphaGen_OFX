"""LTX hook probe: a throw-away Flame Python hook to find out whether polling with
flame.schedule_idle_event hurts Flame's interactive responsiveness (macOS report, 2026-12),
and whether a background thread may hand work to the UI thread with schedule_idle_event.

Install: copy this file into /opt/Autodesk/shared/python/ (and move ltx_alphagen_hook.py out
of that folder first). Pick the mode BEFORE starting Flame; it is read once at start-up:

    mkdir -p ~/ltxag_hookprobe && echo idle1 > ~/ltxag_hookprobe/mode

Modes:
    off         loaded, does nothing (baseline with this file installed)
    idle1       schedule_idle_event every 1 s, does nothing else (what ltx_alphagen_hook.py does)
    idle1_ls    the same, plus one os.listdir per tick (exactly what ltx_alphagen_hook.py does)
    idle10      schedule_idle_event every 10 s (the rate of Autodesk's watch_folder.py example)
    idle0       schedule_idle_event with delay 0: as often as Flame allows (amplifies the overhead)
    idle1_busy  every 1 s with 30 ms of blocking work on the UI thread (a reference for "any work")
    thread      a background thread sleeps 1 s and lists a folder; no idle polling at all.
                15 s after start, and whenever ~/ltxag_hookprobe/trigger exists, the thread calls
                schedule_idle_event to run a callback on the UI thread (the thread-safety test)
    thread_step like thread, and the callback steps the Batch frame forward and back (the refresh)

Log: ~/ltxag_hookprobe/log.txt (idle modes write a summary every 30 s: tick count and the
largest gap between ticks, which shows when Flame held the idle events back).
Remove: delete this file from /opt/Autodesk/shared/python and restart Flame.
"""

import os
import threading
import time

DIR = os.path.expanduser("~/ltxag_hookprobe")
LOG = os.path.join(DIR, "log.txt")
TRIGGER = os.path.join(DIR, "trigger")
LS_DIR = os.path.expanduser("~/.cache/ltx-alphagen/run/refresh")

_started = False
_mode = "off"
_ticks = []  # idle tick times (monotonic) since the last summary
_last_summary = 0.0


def _log(msg):
    try:
        os.makedirs(DIR, exist_ok=True)
        with open(LOG, "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')}.{int(time.time() * 1000) % 1000:03d} [{_mode}] {msg}\n")
    except OSError:
        pass


MODES = ["off", "idle1", "idle1_ls", "idle10", "thread", "thread_step", "idle0", "idle1_busy"]  # also 1..8


def _read_mode():
    try:
        with open(os.path.join(DIR, "mode")) as f:
            m = f.read().strip() or "off"
    except OSError:
        return "off"
    if m.isdigit() and 1 <= int(m) <= len(MODES):
        return MODES[int(m) - 1]
    return m if m in MODES else f"UNKNOWN '{m}' (does nothing)"


# --- idle polling (on the UI thread) -------------------------------------------------------

def _idle_tick():
    global _last_summary
    import flame

    now = time.monotonic()
    _ticks.append(now)
    if _mode == "idle1_busy":
        time.sleep(0.03)  # 30 ms of work that blocks the UI thread
    if _mode == "idle1_ls":
        try:
            os.listdir(LS_DIR)
        except OSError:
            pass
    if now - _last_summary >= 30 and len(_ticks) > 1:
        gaps = [b - a for a, b in zip(_ticks, _ticks[1:])]
        _log(f"{len(_ticks)} ticks in {now - _ticks[0]:.1f} s, gap mean {sum(gaps) / len(gaps):.2f} s, "
             f"max {max(gaps):.2f} s, main thread={threading.current_thread() is threading.main_thread()}")
        _ticks[:] = [now]
        _last_summary = now
    try:
        flame.schedule_idle_event(_idle_tick, delay={"idle10": 10, "idle0": 0}.get(_mode, 1))
    except Exception as exc:  # noqa: BLE001
        _log(f"reschedule failed, polling stops: {type(exc).__name__}: {exc}")


# --- background thread (sleeps on an OS timer, never on the UI thread) ---------------------

def _on_ui(requested, why):
    import flame

    main = threading.current_thread() is threading.main_thread()
    try:
        frame = int(flame.batch.current_frame.get_value())
    except Exception as exc:  # noqa: BLE001
        frame = f"unreadable ({type(exc).__name__}: {exc})"
    _log(f"callback ({why}) ran {time.monotonic() - requested:.3f} s after the request; "
         f"main thread={main}; batch frame={frame}")
    if _mode == "thread_step" and isinstance(frame, int):
        attr = flame.batch.current_frame
        other = frame - 1 if frame > 1 else frame + 1
        attr.set_value(other)

        def back():
            attr.set_value(frame)
            _log(f"stepped {frame} -> {other} -> {frame}")

        flame.schedule_idle_event(back, delay=1)


def _thread_loop():
    import flame

    t0 = time.monotonic()
    self_test_done = False
    while True:
        time.sleep(1)
        try:
            os.listdir(LS_DIR)
        except OSError:
            pass
        why = None
        if not self_test_done and time.monotonic() - t0 >= 15:
            self_test_done, why = True, "self-test"
        elif os.path.exists(TRIGGER):
            try:
                os.unlink(TRIGGER)
            except OSError:
                pass
            why = "trigger"
        if why:
            requested = time.monotonic()
            _log(f"thread: calling schedule_idle_event from a non-main thread ({why})")
            try:
                flame.schedule_idle_event(lambda r=requested, w=why: _on_ui(r, w), delay=0)
                _log("thread: schedule_idle_event returned")
            except Exception as exc:  # noqa: BLE001
                _log(f"thread: schedule_idle_event raised {type(exc).__name__}: {exc}")


# --- Flame entry point ----------------------------------------------------------------------

def app_initialized(project_name):  # noqa: ARG001 - Flame hook signature
    global _started, _mode, _last_summary
    if _started:
        return
    _started = True
    _mode = _read_mode()
    _log(f"loaded, mode {_mode}")
    import flame

    if _mode in ("idle1", "idle1_ls", "idle10", "idle0", "idle1_busy"):
        _last_summary = time.monotonic()
        flame.schedule_idle_event(_idle_tick, delay=1)
    elif _mode in ("thread", "thread_step"):
        threading.Thread(target=_thread_loop, name="ltxag-hookprobe", daemon=True).start()
        _log("background thread started")

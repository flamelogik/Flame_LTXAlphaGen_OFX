"""A stand-in for `ltx_worker.py --serve` that makes the dummy worker's luminance "mattes" (no torch), so the
CLI's real-worker path (resident server in the state folder, Unload, flame_pid, cancel) runs without a GPU.
ltxag-run uses it when $LTXAG_TEST_WORKER names it (test hook). Seconds per denoising step: $FAKE_STEP_S.
$LTXAG_DUMMY_EMPTY_OVER as for the dummy; $FAKE_LOG: one JSON line per request (pid, chunks, unload).
"""

import argparse
import json
import os
import socket
import sys
import threading
import time

sys.path.insert(0, os.environ["FAKE_WORKER_DIR"])  # the bundle's worker folder (ltxag_worker)

import numpy as np  # noqa: E402

from ltxag_worker import transport  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--serve", required=True)
    p.add_argument("--precision", default="fp8")
    p.add_argument("--flame-pid", type=int, default=0)
    a, _ = p.parse_known_args()
    info_path = a.serve + ".json"

    def info(state: str) -> None:
        tmp = f"{info_path}.tmp{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump({"pid": os.getpid(), "precision": a.precision, "state": state, "time": time.time(),
                       "name": "python3", "vram_gb": 1.0, "home": os.environ.get("HOME", "")}, f)
        os.replace(tmp, info_path)

    def watch_parent() -> None:  # as the real server: exit when the "Flame" (here: the CLI) is gone
        while True:
            try:
                os.kill(a.flame_pid, 0)
            except ProcessLookupError:
                os._exit(4)
            time.sleep(0.5)

    if a.flame_pid:
        threading.Thread(target=watch_parent, daemon=True).start()
    info("loading")
    if os.path.exists(a.serve):
        os.unlink(a.serve)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(a.serve)
    srv.listen(4)
    info("ready")
    step_s = float(os.environ.get("FAKE_STEP_S", "0.02"))
    while True:
        conn, _ = srv.accept()
        with conn:
            f = conn.makefile("rwb", buffering=0)
            req = json.loads(f.readline().decode() or "{}")
            info("busy")
            if os.environ.get("FAKE_LOG"):  # decision 87 tests: which server ran which request
                with open(os.environ["FAKE_LOG"], "a") as log:
                    log.write(json.dumps({"pid": os.getpid(), "chunks": req["chunks"],
                                          "unload": req.get("unload", True)}) + "\n")
            empty_over = int(os.environ.get("LTXAG_DUMMY_EMPTY_OVER", "0") or 0) or 1 << 30
            for i, (start, n) in enumerate(req["chunks"]):
                frames = transport.read_frames_range(req["in"], start, n)
                f.write(f"stage {i} denoising\n".encode())
                for k in range(8):
                    time.sleep(step_s)
                    f.write(f"step {i} {k + 1} 8\n".encode())
                rgb = frames.astype(np.float32)
                luma = np.clip(rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722, 0.0, 1.0)
                if n > empty_over:  # as dummy_worker.py: long chunks come back empty
                    luma[:] = 0.0
                transport.write_mattes(f"{req['out_prefix']}_{i}.bin", luma)
                f.write(f"chunk_done {i}\n".encode())
            f.write(b"vram 20.5 3.0 4.0 0.0 fake\n")
            leaving = req.get("unload", True)
            info("exiting" if leaving else "ready")
            f.write(b"done\n")
            f.close()  # as the real server's handle(): its file goes with the call, so the client sees EOF
            if leaving:
                break
    srv.close()
    os.unlink(a.serve)
    os.unlink(info_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

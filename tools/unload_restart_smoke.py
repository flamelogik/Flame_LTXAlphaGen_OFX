"""Unload forced on for a run after an Unload-off run (ofx/MEMORY.md "Per-run overrides"), real model.

  <LTX venv python> unload_restart_smoke.py MODEL_DIR EMBEDDINGS

Run 1: fp8, Unload off -> the resident server stays (transformer kept). Run 2: fp8, Unload on (what the
plugin writes when the run needs it) -> job.py asks for per-chunk rebuilds, the server answers "restart".
Checks: the first server is gone before the second starts loading (log order and pids), and the GPU
memory falls back to the baseline in between (nvidia-smi sampled every 0.1 s). Linux, CUDA only.
Uses resident_smoke's run dir and cache root under /dev/shm. Exit 0 = all pass.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time

import resident_smoke as rs


def used_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(out.split()[0])


def main() -> int:
    rs.MODEL_DIR, rs.EMB = sys.argv[1], sys.argv[2]
    os.makedirs(rs.RUN, exist_ok=True)
    frames, truth = rs.make_frames(rs.W, rs.H, rs.N)
    baseline = used_mib()
    try:
        rc, t1, _, keys = rs.run_job("keep", frames, truth, "fp8", unload=False)
        pid1 = rs.info().get("pid")
        held = used_mib()
        rs.check("run 1 (Unload off): server stays", rc == 0 and rs.alive(pid1),
                 f"{t1:.1f} s, pid {pid1}, GPU {baseline} -> {held} MiB")
        samples: list[tuple[float, int]] = []
        stop = threading.Event()

        def sample() -> None:
            while not stop.is_set():
                samples.append((time.time(), used_mib()))
                time.sleep(0.1)

        threading.Thread(target=sample, daemon=True).start()
        t_start = time.time()
        proc, _, keys2 = rs.run_job("unld", frames, truth, "fp8", unload=True, background=True)
        pid2 = 0
        while proc.poll() is None:
            p = rs.info().get("pid")
            if p and p != pid1:
                pid2 = p
                gone_at_load = not rs.alive(pid1)
                break
            time.sleep(0.05)
        rc2 = proc.wait()
        stop.set()
        rs.check("run 2 (Unload on): a new server", rc2 == 0 and pid2 and pid2 != pid1, f"pid {pid1} -> {pid2}")
        rs.check("run 2: the first server was gone when the second appeared", bool(pid2) and gone_at_load)
        low = min((u for t, u in samples if t >= t_start), default=-1)
        rs.check("GPU memory back to the baseline in between", 0 <= low <= baseline + 512,
                 f"baseline {baseline}, held {held}, lowest during the switch {low} MiB")
        rs.check("run 2: matte correct", rs.matte_error(keys2, truth) < 0.02,
                 f"max err {rs.matte_error(keys2, truth):.4f}")
        rs.check("run 2: server exited after the job (Unload on)", rs.wait_until(lambda: not rs.alive(pid2), 60))
    finally:
        shutil.rmtree(rs.RUN, ignore_errors=True)
        shutil.rmtree(rs.ROOT, ignore_errors=True)
    failed = [n for n, ok, _ in rs.results if not ok]
    print(f"{len(rs.results) - len(failed)}/{len(rs.results)} passed" + (f"; FAILED: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

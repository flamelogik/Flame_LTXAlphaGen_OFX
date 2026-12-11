"""A stand-in for `ltx_worker.py --serve` (no torch, no model) for job.py's ResidentChannel tests.

Speaks the server side of the protocol: socket + info file, one request per connection, "restart"
when the request's rebuild_transformer differs from its own flag, exit after a job with unload.
Exiting takes $FAKE_EXIT_DELAY seconds with the info file in state "exiting" (as the real server
while it releases its memory). Appends "start|load|exit <pid> <time>" lines to $FAKE_LOG.
"""

import argparse
import json
import os
import socket
import sys
import time


def note(what: str) -> None:
    with open(os.environ["FAKE_LOG"], "a") as f:
        f.write(f"{what} {os.getpid()} {time.time():.4f}\n")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--serve", required=True)
    p.add_argument("--precision", default="fp8")
    p.add_argument("--offload", default="off")
    p.add_argument("--sim-vram-gb", type=float, default=0.0)
    p.add_argument("--rebuild-transformer", action="store_true")
    a, _ = p.parse_known_args()
    info_path = a.serve + ".json"

    def info(state: str) -> None:
        tmp = f"{info_path}.tmp{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump({"pid": os.getpid(), "precision": a.precision, "state": state, "time": time.time(),
                       "vram_gb": 1.0}, f)
        os.replace(tmp, info_path)

    note("start")
    info("loading")
    note("load")  # the real server loads its engine here
    if os.path.exists(a.serve):
        os.unlink(a.serve)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(a.serve)
    srv.listen(8)
    info("ready")
    while True:
        conn, _ = srv.accept()
        with conn:
            f = conn.makefile("rwb", buffering=0)
            req = json.loads(f.readline().decode() or "{}")
            if bool(req.get("rebuild_transformer", a.rebuild_transformer)) != a.rebuild_transformer:
                info("exiting")  # before the reply, as the real server does
                f.write(b"restart\n")
                break
            f.write(b"info fake job\n")
            leaving = req.get("unload", True)
            if leaving:
                info("exiting")  # before "done", as the real server does
            if os.environ.get("FAKE_DONE_GAP"):
                time.sleep(float(os.environ["FAKE_DONE_GAP"]))  # a slow machine (macOS CI): widen the gap
            f.write(b"done\n")
            if leaving:
                break
    srv.close()
    info("exiting")
    os.unlink(a.serve)
    time.sleep(float(os.environ.get("FAKE_EXIT_DELAY", "0")))
    os.unlink(info_path)
    note("exit")
    return 0


if __name__ == "__main__":
    sys.exit(main())

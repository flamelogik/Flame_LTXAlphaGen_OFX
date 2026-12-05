"""A real Low Memory (RAM offload) job on a machine with little RAM, simulated by a memory cgroup.

  <LTX venv python> ram_cgroup_test.py MODEL_DIR EMBEDDINGS OUT TAG LIMIT [--ballast GB] [--no-adj]

Runs job.py (resident worker, HD x 33, fp8, Memory low, offload ram, Unload on) inside its own user
systemd scope: MemoryMax=LIMIT, MemorySwapMax=0, OOMPolicy=continue (systemd 252: only OOMPolicy=kill
sets memory.oom.group=1, `man systemd.scope`; continue keeps the other processes when one is killed).
--ballast GB adds a process in the same scope that touches GB of memory and sleeps (a stand-in for
Flame, oom_score_adj 0). --no-adj resets the worker's oom_score_adj to 0 once it has started (lowering
back to 0 needs no privilege), to compare with the worker's own 1000. The OOM killer acts inside the
cgroup only. Writes OUT/TAG.txt: what happened (kills, timings, the job's status as job.py reports it).
Linux, CUDA. Uses its own run dir, cache root and staging names (ltxag_job_<pid>-...).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER_DIR = os.path.join(HERE, "..", "worker")
sys.path.insert(0, WORKER_DIR)
sys.path.insert(0, HERE)

from ltxag_worker import transport  # noqa: E402
from worker_smoke import make_frames  # noqa: E402

W, H, N = 1920, 1080, 33
BALLAST = ("import sys, time; n = int(float(sys.argv[1]) * 2**30); a = bytearray(n); "
           "a[::4096] = b'\\x01' * len(range(0, n, 4096)); print('ballast ready', flush=True); time.sleep(3600)")


def main() -> int:
    model_dir, emb, out, tag, limit = sys.argv[1:6]
    ballast = float(sys.argv[sys.argv.index("--ballast") + 1]) if "--ballast" in sys.argv else 0.0
    no_adj = "--no-adj" in sys.argv
    os.makedirs(out, exist_ok=True)
    run = f"/dev/shm/ltxag_{os.getpid()}_cgrun"
    root = f"/dev/shm/ltxag_{os.getpid()}_cgcache"
    os.makedirs(run, exist_ok=True)
    sock = f"{run}/worker.sock"
    job_id = f"{os.getpid()}-cg-{tag}"
    inp = f"/dev/shm/ltxag_job_{job_id}_in.bin"
    frames, _ = make_frames(W, H, N)
    with open(inp, "wb") as f:
        f.write(transport.HEADER.pack(transport.IN_MAGIC, transport.VERSION, W, H, N, 3))
        frames.astype("<f2").tofile(f)
    m = {"job_id": job_id, "node_id": "cgtest", "input": inp, "width": W, "height": H, "frames": N,
         "chunks": [[0, N]], "frame_keys": [f"cg{i:014x}" for i in range(N)], "contrib": [[[0, 1.0]]] * N,
         "cache_root": root, "worker": os.path.join(WORKER_DIR, "ltx_worker.py"), "worker_python": sys.executable,
         "worker_args": ["--model-dir", model_dir, "--embeddings", emb], "worker_socket": sock,
         "model_dir": model_dir, "unload": True, "flame_pid": 0, "colour": "Bypass", "ocio_config": "",
         "seed": 1234, "seconds": 0, "simulate": "none", "precision": "fp8", "memory": "low", "offload": "ram",
         "title": tag}
    mpath = f"/dev/shm/ltxag_job_{job_id}.json"
    with open(mpath, "w") as f:
        json.dump(m, f)
    unit = f"ltxag-cg-{os.getpid()}"
    job = f"exec {sys.executable} -I -B {os.path.join(WORKER_DIR, 'job.py')} {mpath} --no-ui"
    inner = (f"{sys.executable} -I -c \"{BALLAST}\" {ballast} & sleep 20; {job}" if ballast else job)
    cmd = ["systemd-run", "--user", "--scope", "--quiet", f"--unit={unit}", "-p", f"MemoryMax={limit}",
           "-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue", "bash", "-c", inner]
    lines = [f"{tag}: MemoryMax={limit} ballast={ballast} GB worker adj={'0 (reset)' if no_adj else '1000 (own)'}"]
    t0 = time.time()
    proc = subprocess.Popen(cmd)
    cg = ""
    worker_pid, adj_seen, peak, ballast_pid, events = 0, "", 0.0, 0, ""
    while proc.poll() is None and time.time() - t0 < 1200:
        if not cg:
            r = subprocess.run(["systemctl", "--user", "show", "-p", "ControlGroup", "--value", f"{unit}.scope"],
                               capture_output=True, text=True)
            if r.stdout.strip():
                cg = "/sys/fs/cgroup" + r.stdout.strip()
                with open(f"{cg}/memory.oom.group") as f:
                    lines.append(f"cgroup {cg}: memory.oom.group={f.read().strip()}")
        if cg:
            try:
                with open(f"{cg}/memory.events") as f:
                    events = " ".join(f.read().split())
                with open(f"{cg}/memory.current") as f:
                    peak = max(peak, int(f.read()) / 2**30)
                with open(f"{cg}/cgroup.procs") as f:
                    pids = [int(p) for p in f.read().split()]
            except OSError:
                pids = []
            for p in pids:
                try:
                    with open(f"/proc/{p}/cmdline", "rb") as f:
                        c = f.read()
                except OSError:
                    continue
                if b"ltx_worker.py" in c and b"--serve" in c and not worker_pid:
                    worker_pid = p
                    if no_adj:
                        time.sleep(0.5)  # after its own write at start
                        with open(f"/proc/{p}/oom_score_adj", "w") as f:
                            f.write("0")
                if b"bytearray" in c and not c.split(b"\0")[0].endswith(b"bash"):
                    ballast_pid = p
            if worker_pid and not adj_seen:
                try:
                    with open(f"/proc/{worker_pid}/oom_score_adj") as f:
                        adj_seen = f.read().strip()
                    lines.append(f"worker pid {worker_pid} oom_score_adj {adj_seen} at {time.time() - t0:.0f} s")
                except OSError:
                    pass
        time.sleep(0.5)
    rc = proc.poll()
    if rc is None:
        lines.append("timed out after 1200 s: stopping the scope")
        subprocess.run(["systemctl", "--user", "stop", f"{unit}.scope"])
        proc.wait()
    lines.append(f"job.py exit {proc.returncode} after {time.time() - t0:.0f} s; cgroup peak {peak:.1f} GB")
    try:
        with open(os.path.join(root, "jobs", job_id + ".json")) as f:
            st = json.load(f)
        lines.append(f"job status: {st.get('state')}: {st.get('message')}")
    except OSError as exc:
        lines.append(f"no job status ({exc})")
    lines.append("memory.events (last seen): " + events)
    alive = lambda p: p and os.path.exists(f"/proc/{p}")  # noqa: E731
    lines.append(f"after: worker {worker_pid} {'alive' if alive(worker_pid) else 'gone'}; ballast {ballast_pid} "
                 f"{'alive' if alive(ballast_pid) else 'gone'}")
    j = subprocess.run(["journalctl", "--user", "-u", f"{unit}.scope", "--no-pager", "-o", "cat"],
                       capture_output=True, text=True).stdout
    lines += ["journal: " + x for x in j.splitlines()[-6:]]
    subprocess.run(["systemctl", "--user", "stop", f"{unit}.scope"], capture_output=True)
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(out, f"{tag}.txt"), "w") as f:
        f.write(text + "\n")
    for p in (inp, mpath):
        if os.path.exists(p):
            os.unlink(p)
    shutil.rmtree(run, ignore_errors=True)
    shutil.rmtree(root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

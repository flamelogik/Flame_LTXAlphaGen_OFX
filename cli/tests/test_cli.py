"""ltxag-run end to end with the dummy worker (cli/CLAUDE.md). ctest `cli` sets:
  LTXAG_RUN             the bundle's Contents/Resources/bin/ltxag-run
  LTXAG_TEST_JOB_PYTHON a python with numpy (job.py and the export run under it)
GPU and host memory are fixed with $LTXAG_TEST_VRAM_GB / $LTXAG_TEST_RAM_GB, so the plan is the same on
any machine.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import zlib

import numpy as np

RUN = os.environ.get("LTXAG_RUN", "")
PY = os.environ.get("LTXAG_TEST_JOB_PYTHON", sys.executable)
RESOURCES = os.path.dirname(os.path.dirname(RUN))
sys.path.insert(0, os.path.join(RESOURCES, "worker"))
ESTIMATE_KEYS = {"plan", "need_gb", "available_gb", "fits", "ram_need_gb"}


def slurp(path: str, mode: str = "rb"):
    with open(path, mode) as f:
        return f.read()


def write_ltxa(path: str, w: int, h: int, n: int, c: int, speed: int = 3) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    a = np.zeros((n, h, w, c), np.float16)
    for f in range(n):
        disc = ((xx - (w // 6 + speed * f)) ** 2 + (yy - h // 2) ** 2 < (h // 9) ** 2).astype(np.float32)
        a[f, ..., 0] = 0.2 + 0.6 * disc
        a[f, ..., 1] = 0.3 + 0.5 * disc
        a[f, ..., 2] = 0.1
        if c == 4:
            a[f, ..., 3] = disc
    with open(path, "wb") as fh:
        fh.write(struct.pack("<4sIIIII", b"LTXA", 1, w, h, n, c))
        a.tofile(fh)
    return a


def read_png16(path: str) -> np.ndarray:
    data = slurp(path)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, w = 8, b"", 0
    while pos < len(data):
        n, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        assert zlib.crc32(kind + body) & 0xFFFFFFFF == struct.unpack(">I", data[pos + 8 + n:pos + 12 + n])[0]
        if kind == b"IHDR":
            w, h, depth, ctype = struct.unpack(">IIBB", body[:10])
            assert (depth, ctype) == (16, 0)
        elif kind == b"IDAT":
            idat += body
        pos += 12 + n
    raw = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(h, 1 + 2 * w)
    assert (raw[:, 0] == 0).all()
    return raw[:, 1:].copy().view(">u2").astype(np.float32) / 65535.0


def read_exr_a(path: str) -> np.ndarray:
    """Just enough OpenEXR for our own files: a scanline header, channel A half, no compression."""
    data = slurp(path)
    magic, version = struct.unpack("<ii", data[:8])
    assert (magic, version) == (20000630, 2)
    pos, attrs = 8, {}
    while data[pos] != 0:
        name_end = data.index(b"\0", pos)
        type_end = data.index(b"\0", name_end + 1)
        size = struct.unpack("<i", data[type_end + 1:type_end + 5])[0]
        attrs[data[pos:name_end].decode()] = data[type_end + 5:type_end + 5 + size]
        pos = type_end + 5 + size
    pos += 1
    assert attrs["compression"] == b"\0" and attrs["channels"].startswith(b"A\0")
    x0, y0, x1, y1 = struct.unpack("<iiii", attrs["dataWindow"])
    w, h = x1 - x0 + 1, y1 - y0 + 1
    offsets = struct.unpack(f"<{h}Q", data[pos:pos + 8 * h])
    out = np.zeros((h, w), np.float32)
    for y, off in enumerate(offsets):
        ly, size = struct.unpack("<ii", data[off:off + 8])
        assert ly == y and size == 2 * w
        out[y] = np.frombuffer(data[off + 8:off + 8 + size], "<f2")
    return out


def read_matte(path: str) -> np.ndarray:
    data = slurp(path)
    magic, _, w, h, n, c = struct.unpack("<4sIIIII", data[:24])
    assert magic == b"LTXM" and (n, c) == (1, 1)
    return np.frombuffer(data[24:], "<f2").reshape(h, w).astype(np.float32)


def dummy_matte(frames: np.ndarray, box) -> np.ndarray:
    """What the dummy worker gives for the staged crop (its luminance), pasted into the full frame."""
    x, y, w, h = box
    crop = frames[:, y:y + h, x:x + w, :3].astype(np.float32)
    luma = np.clip(crop[..., 0] * 0.2126 + crop[..., 1] * 0.7152 + crop[..., 2] * 0.0722, 0, 1)
    full = np.zeros(frames.shape[:3], np.float32)
    full[:, y:y + h, x:x + w] = luma.astype(np.float16).astype(np.float32)
    return full


def descendants_alive(state: str) -> list[str]:
    """Processes whose command line mentions this test's state folder (job.py, workers, servers)."""
    found = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace")
            with open(f"/proc/{pid}/stat") as f:
                st = f.read().rsplit(")", 1)[1].split()[0]
        except OSError:
            continue
        if state in cmd and st != "Z":
            found.append(f"{pid}: {cmd}")
    return found


@unittest.skipUnless(RUN and os.path.exists(RUN), "LTXAG_RUN not set (run through ctest)")
class CliTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="ltxag-cli-")
        self.dir = self.tmp.name
        self.state = os.path.join(self.dir, "state")
        self.out = os.path.join(self.dir, "out")
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("LTXAG_SIM", "LTXAG_OFFLOAD"))}
        self.env.update(LTXAG_TEST_VRAM_GB="40,48", LTXAG_TEST_RAM_GB="100,128")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_cli(self, *args: str, env: dict | None = None, timeout: float = 120) -> tuple[int, list[str], str]:
        p = subprocess.run([RUN, *args], capture_output=True, text=True, env=env or self.env, timeout=timeout)
        return p.returncode, p.stdout.splitlines(), p.stderr

    def job_args(self, inp: str, *extra: str) -> list[str]:
        return ["--state-dir", self.state, "--in", inp, "--out", self.out, "--name", "m", "--first", "1001",
                "--dummy", "--dummy-seconds", "0.3", "--job-python", PY, *extra]

    # -- arguments --

    def test_help_and_version(self) -> None:
        rc, out, _ = self.run_cli("--help")
        self.assertEqual(rc, 0)
        text = "\n".join(out)
        for opt in ("--state-dir", "--in", "--first", "--out", "--name", "--overwrite", "--colour", "--colour-tag",
                    "--precision", "--chunk", "--merge", "--hold", "--roi", "--roi-margin", "--black-out", "--limit",
                    "--seed", "--memory", "--format", "--result", "--estimate", "--config", "--model-dir",
                    "--ltx-python", "--embeddings", "--roi-follow"):
            self.assertIn(opt, text)
        rc, out, _ = self.run_cli("--version")
        self.assertEqual(rc, 0)
        self.assertTrue(out[0].startswith("ltxag-run "))

    def test_usage_errors(self) -> None:
        inp = os.path.join(self.dir, "in.ltxa")
        write_ltxa(inp, 64, 48, 3, 3)
        for args in (["--bogus"], ["--in", inp, "--out", self.out, "--name", "m"],
                     ["--state-dir", "relative/state", "--in", inp, "--out", self.out, "--name", "m"],
                     self.job_args(inp, "--hold", "3"), self.job_args(inp, "--memory", "low", "--precision", "bf16"),
                     self.job_args(inp, "--chunk", "tiny"), ["--estimate", "--width", "100"],
                     self.job_args(inp, "--black-out"), self.job_args(inp, "--roi", "10,10,1000,10"),
                     self.job_args(inp, "--roi-follow"), self.job_args(inp, "--roi-follow", "--roi", "none")):
            rc, out, _ = self.run_cli(*args)
            self.assertEqual(rc, 2, args)
            self.assertTrue(any(line.startswith("ltxag error ") for line in out), args)

    def test_bad_input(self) -> None:
        bad = os.path.join(self.dir, "bad.ltxa")
        with open(bad, "wb") as f:
            f.write(struct.pack("<4sIIIII", b"LTXA", 1, 64, 48, 3, 3) + b"\0" * 10)
        rc, out, _ = self.run_cli(*self.job_args(bad))
        self.assertEqual(rc, 2)
        self.assertEqual(json.loads(out[-1])["state"], "failed")

    # -- estimate --

    def test_estimate_keys(self) -> None:
        rc, out, _ = self.run_cli("--estimate", "--width", "1920", "--height", "1080", "--frames", "200")
        self.assertEqual(rc, 0)
        e = json.loads(out[-1])
        self.assertEqual(set(e), ESTIMATE_KEYS)
        self.assertTrue(e["fits"])
        self.assertEqual(e["plan"]["memory"], "fast")
        env = dict(self.env, LTXAG_TEST_VRAM_GB="20,24")
        rc, out, _ = self.run_cli("--estimate", "--width", "1920", "--height", "1080", "--frames", "145",
                                  "--precision", "bf16", "--hold", "1", "--memory", "fast", env=env)
        e = json.loads(out[-1])
        self.assertEqual(set(e), ESTIMATE_KEYS)
        self.assertFalse(e["fits"])
        self.assertGreater(e["need_gb"], e["available_gb"])

    def real_setup(self) -> list[str]:
        """A config as Setup writes it, with the fake resident server instead of ltx_worker.py."""
        models = os.path.join(self.dir, "models")
        os.makedirs(os.path.join(models, "diffusion_models"))
        emb = os.path.join(self.dir, "prompt-empty.safetensors")
        with open(emb, "w") as f:
            f.write("x")
        h = 1469598103934665603
        for b in slurp(os.path.join(RESOURCES, "licence.txt")):
            h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        cfg = os.path.join(self.dir, "config.conf")
        with open(cfg, "w") as f:
            f.write(f"model_dir={models}\nltx_python={PY}\nlicence_accepted=2026-12-25\nlicence_hash={h:016x}\n"
                    "models_ready=2026-12-25\n")
        self.env.update(LTXAG_TEST_WORKER=os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_server.py"),
                        FAKE_WORKER_DIR=os.path.join(RESOURCES, "worker"))
        return ["--config", cfg, "--embeddings", emb]

    def test_real_path_resident(self) -> None:
        """The real-worker wiring with a fake resident server: socket in the state folder, Unload at the end,
        no process left; the licence gate as in a release build."""
        inp = os.path.join(self.dir, "in.ltxa")
        frames = write_ltxa(inp, 200, 120, 12, 3)
        setup = self.real_setup()
        args = [a for a in self.job_args(inp, *setup, "--hold", "1") if a != "--dummy"]
        rc, out, err = self.run_cli(*args)
        self.assertEqual(rc, 0, err + "\n".join(out))
        rec = json.loads(out[-1])
        self.assertEqual(rec["state"], "done")
        self.assertEqual(rec["settings"]["worker"], "ltx")
        self.assertIsNotNone(rec["gpu"]["vram_peak_gb"])
        np.testing.assert_allclose(read_matte(os.path.join(self.out, "m.1004.matte")),
                                   dummy_matte(frames, (0, 0, 200, 120))[3], atol=1e-3)
        self.assertTrue(os.path.exists(os.path.join(self.state, "run", "worker.out")))
        self.assertFalse(os.path.exists(os.path.join(self.state, "run", "worker.sock.json")))
        self.assertEqual(descendants_alive(self.state), [])
        # Licence gate: a changed hash refuses as a usage/setup error.
        cfg = setup[1]
        with open(cfg, "a") as f:
            f.write("licence_hash=0000000000000000\n")
        rc, out, _ = self.run_cli(*args, "--overwrite")
        self.assertEqual(rc, 2)
        self.assertTrue(any(line.startswith("ltxag error setup") for line in out))

    def test_stale_worker_record_ignored(self) -> None:
        """A worker.sock.json left by a killed run whose pid now belongs to another process (review of PR #14):
        the run neither reuses nor waits for it, and never kills that process."""
        inp = os.path.join(self.dir, "in.ltxa")
        write_ltxa(inp, 200, 120, 12, 3)
        args = [a for a in self.job_args(inp, *self.real_setup(), "--hold", "1") if a != "--dummy"]
        bystander = subprocess.Popen(["sleep", "300"], start_new_session=True)
        try:
            run = os.path.join(self.state, "run")
            os.makedirs(run, exist_ok=True)
            with open(os.path.join(run, "worker.sock.json"), "w") as f:
                json.dump({"pid": bystander.pid, "precision": "bf16", "state": "busy", "time": time.time(),
                           "name": "python3", "vram_gb": 30.0}, f)
            rc, out, err = self.run_cli(*args, timeout=90)
            self.assertEqual(rc, 0, err)
            self.assertEqual(json.loads(out[-1])["state"], "done")
            self.assertIsNone(bystander.poll(), "the process named in the stale record was killed")
        finally:
            bystander.kill()
            bystander.wait()

    def test_sigterm_resident(self) -> None:
        """SIGTERM while the resident server (own session, started by job.py) works: nothing survives."""
        inp = os.path.join(self.dir, "in.ltxa")
        write_ltxa(inp, 128, 96, 60, 3)
        setup = self.real_setup()
        env = dict(self.env, FAKE_STEP_S="5")
        args = [a for a in self.job_args(inp, *setup, "--hold", "1", "--chunk", "quarter") if a != "--dummy"]
        p = subprocess.Popen([RUN, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        info = os.path.join(self.state, "run", "worker.sock.json")
        deadline = time.time() + 30
        while time.time() < deadline and not os.path.exists(info):
            time.sleep(0.1)
        time.sleep(1.0)
        rec = json.loads(slurp(info, "r"))
        self.assertEqual(rec["home"], os.path.join(self.state, "home"))  # children never see the caller's HOME
        p.send_signal(signal.SIGTERM)
        out, _ = p.communicate(timeout=60)
        self.assertEqual(p.returncode, 143)
        self.assertEqual(json.loads(out.splitlines()[-1])["state"], "cancelled")
        self.assertEqual(descendants_alive(self.state), [])
        with self.assertRaises(ProcessLookupError):
            os.kill(rec["pid"], 0)
        self.assertEqual(os.listdir(self.out), [])

    # -- runs --

    def test_dummy_run_matte(self) -> None:
        inp = os.path.join(self.dir, "in.ltxa")
        frames = write_ltxa(inp, 640, 360, 40, 4)
        result = os.path.join(self.dir, "r.json")
        rc, out, err = self.run_cli(*self.job_args(inp, "--result", result, "--hold", "1"))
        self.assertEqual(rc, 0, err)
        rec = json.loads(out[-1])
        self.assertEqual(rec, json.loads(slurp(result, "r")))
        self.assertEqual(rec["state"], "done")
        self.assertEqual(rec["input_sha256"], hashlib.sha256(slurp(inp)).hexdigest())
        self.assertEqual((rec["plate_first"], rec["plate_last"]), (1001, 1040))
        self.assertEqual(rec["chunks"], [[0, 40, 1]])
        self.assertEqual(rec["settings"]["memory"], "fast")
        self.assertEqual(rec["settings"]["direction"], "forward")
        self.assertEqual(rec["empty_frames"], [])
        self.assertEqual(rec["empty_chunks"], [])
        box = rec["roi"]
        self.assertEqual(box[2] % 32, 0)
        self.assertTrue(out[0].startswith("ltxag plan chunks=1 frames=40 roi="))
        kinds = {line.split()[1] for line in out[:-1]}
        self.assertTrue({"plan", "stage", "step", "chunk_done"} <= kinds, kinds)
        self.assertIn("ltxag chunk_done 0 40/40", out)
        want = dummy_matte(frames, box)
        for f in (0, 17, 39):
            got = read_matte(os.path.join(self.out, f"m.{1001 + f:04d}.matte"))
            np.testing.assert_allclose(got, want[f], atol=1e-3)
        self.assertEqual(sorted(os.listdir(self.out)), [f"m.{1001 + f:04d}.matte" for f in range(40)])
        self.assertEqual(os.listdir(os.path.join(self.state, "staging")), [])
        self.assertEqual(os.listdir(os.path.join(self.state, "cache")), [])
        self.assertTrue(os.path.getsize(os.path.join(self.state, "logs", "ltx-alphagen.log")) > 0)
        self.assertEqual(descendants_alive(self.state), [])

    def test_reverse(self) -> None:
        """Decision 84: --reverse stages last to first; every output keeps its own plate frame's matte."""
        inp = os.path.join(self.dir, "in.ltxa")
        frames = write_ltxa(inp, 640, 360, 50, 4)
        rc, out, err = self.run_cli(*self.job_args(inp, "--hold", "1", "--chunk", "quarter", "--reverse"))
        self.assertEqual(rc, 0, err)
        rec = json.loads(out[-1])
        self.assertEqual(rec["state"], "done")
        self.assertEqual(rec["settings"]["direction"], "reverse")
        self.assertEqual(len(rec["chunks"]), 2)
        want = dummy_matte(frames, rec["roi"])
        for f in range(50):
            got = read_matte(os.path.join(self.out, f"m.{1001 + f:04d}.matte"))
            np.testing.assert_allclose(got, want[f], atol=1e-3, err_msg=f"frame {f}")
        log = slurp(os.path.join(self.state, "logs", "ltx-alphagen.log"), "r")
        self.assertIn("(reverse, last frame first)", log)
        self.assertIn("reverse=True first_frame=1001", log)

    def test_empty_chunk(self) -> None:
        """Decision 86: a chunk whose matte stays black is named in the record (plate numbers); still done."""
        inp = os.path.join(self.dir, "in.ltxa")
        w, h, n = 512, 512, 50
        a = np.zeros((n, h, w, 3), np.float16)
        a[:17] = 0.5  # chunk 2 (frames 17-49 of Quarter's [0, 33], [17, 33]) sees only black
        with open(inp, "wb") as fh:
            fh.write(struct.pack("<4sIIIII", b"LTXA", 1, w, h, n, 3))
            a.tofile(fh)
        rc, out, err = self.run_cli(*self.job_args(inp, "--hold", "1", "--chunk", "quarter", "--roi", "none"))
        self.assertEqual(rc, 0, err)
        rec = json.loads(out[-1])
        self.assertEqual(rec["state"], "done")
        self.assertEqual(rec["empty_chunks"], [[2, 1018, 1050]])
        self.assertIn("warning: Chunk 2 (frames 1018-1050) came back empty", err)
        self.assertEqual(len(rec["empty_frames"]), 33)

    # -- Follow subject (decision 87) --

    @staticmethod
    def pan_clip(path: str, n: int = 60, w: int = 1280, h: int = 540, empty_first: int = 5):
        """A white disc panning left to right over a dark textured background; alpha = the disc grown by 10 px
        (the ROI), empty on the first `empty_first` frames. Returns (frames, disc centres)."""
        rng = np.random.default_rng(11)
        yy, xx = np.mgrid[0:h, 0:w]
        texture = 0.05 + 0.25 * rng.random((h, w)).astype(np.float32)
        a = np.zeros((n, h, w, 4), np.float16)
        centres = []
        for f in range(n):
            cx, cy = 60 + (w - 120) * f / (n - 1), h / 2 + 40 * np.sin(f / 7.0)
            centres.append((cx, cy))
            r2 = (xx - cx) ** 2 + (yy - cy) ** 2
            disc = (r2 < 30 ** 2).astype(np.float32)
            for k in range(3):
                a[f, ..., k] = texture * (1 - disc) + disc
            a[f, ..., 3] = (r2 < 40 ** 2) if f >= empty_first else 0
        with open(path, "wb") as fh:
            fh.write(struct.pack("<4sIIIII", b"LTXA", 1, w, h, n, 4))
            a.tofile(fh)
        return a, centres

    def test_follow_opaque_alpha_plans_plain(self) -> None:
        """--roi-follow on an opaque alpha: no ROI, so no Follow; Chunk Size Auto plans as without the flag
        (the plugin applies the Follow chunk rule only when Follow is on; review of PR #14)."""
        inp = os.path.join(self.dir, "opaque.ltxa")
        a = write_ltxa(inp, 512, 320, 40, 4)
        a[..., 3] = 1.0
        with open(inp, "wb") as fh:
            fh.write(struct.pack("<4sIIIII", b"LTXA", 1, 512, 320, 40, 4))
            a.tofile(fh)
        rc, out, err = self.run_cli(*self.job_args(inp, "--roi-follow", "--hold", "1"))
        self.assertEqual(rc, 0, err)
        rec = json.loads(out[-1])
        self.assertFalse(rec["settings"]["roi_follow"])
        self.assertEqual(rec["settings"]["chunk"], "full")  # Auto's longest size, not Follow's Quarter

    def test_follow_subject(self) -> None:
        """--roi-follow: a 512 crop moves with the disc; every matte lands where the disc is; the empty-alpha
        frames are skipped (black); Black Out keeps working with the moving crop."""
        inp = os.path.join(self.dir, "pan.ltxa")
        frames, centres = self.pan_clip(inp)
        rc, out, err = self.run_cli(*self.job_args(inp, "--roi-follow", "--hold", "1"))
        self.assertEqual(rc, 0, err)
        rec = json.loads(out[-1])
        self.assertEqual(rec["state"], "done")
        self.assertTrue(rec["settings"]["roi_follow"])
        self.assertEqual(rec["settings"]["chunk"], "quarter")  # Auto takes Quarter in Follow mode
        self.assertTrue(out[0].startswith("ltxag plan chunks=3 frames=60 roi=follow:512x512"), out[0])
        roi = rec["roi"]
        self.assertEqual((roi["follow"], roi["w"], roi["h"]), (True, 512, 512))
        self.assertEqual(rec["skipped_frames"], list(range(1001, 1006)))
        self.assertEqual(roi["path"][:5], [None] * 5)
        self.assertEqual(rec["chunks"], [[0, 33, 1], [11, 33, 1], [22, 33, 1]])  # 55 staged frames
        xs = [p[0] for p in roi["path"][5:]]
        self.assertEqual(xs, sorted(xs))  # the crop follows the pan
        self.assertEqual((xs[0], xs[-1]), (0, 1280 - 512))  # clamped at both edges: the disc drifts there
        import job  # the bundle's worker/ (sys.path above)

        luma = frames[..., :3].astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        for f in range(60):
            got = read_matte(os.path.join(self.out, f"m.{1001 + f:04d}.matte"))
            if f < 5:
                self.assertEqual(float(got.max()), 0.0, f"skipped frame {f} must be black")
                continue
            x, y = roi["path"][f]
            want = np.zeros_like(got)
            crop = luma[f, y:y + 512, x:x + 512].astype(np.float16).astype(np.float32)
            want[y:y + 512, x:x + 512] = job.clear_crop_edge(crop, x, y, 1280, 540)  # decision 87: edge glow
            np.testing.assert_allclose(got, want, atol=1e-3, err_msg=f"frame {f}")
            ys, xs_ = np.nonzero(got > 0.8)  # the disc in the matte, where the disc is in the picture
            self.assertLess(abs(xs_.mean() - centres[f][0]), 1.0, f"frame {f}")
            self.assertLess(abs(ys.mean() - centres[f][1]), 1.0, f"frame {f}")
        log = slurp(os.path.join(self.state, "logs", "ltx-alphagen.log"), "r")
        self.assertIn("ROI follow subject: crop 512x512, 5 of 60 frames with an empty alpha", log)
        # Black Out: outside the alpha the staged picture is black, so the matte is the disc (and its 10 px
        # rim of background) only, still at the disc in every frame.
        rc, out, err = self.run_cli(*self.job_args(inp, "--roi-follow", "--hold", "1", "--black-out", "--overwrite"))
        self.assertEqual(rc, 0, err)
        for f in (5, 30, 59):
            got = read_matte(os.path.join(self.out, f"m.{1001 + f:04d}.matte"))
            cx, cy = centres[f]
            yy, xx = np.mgrid[0:540, 0:1280]
            self.assertEqual(float(got[(xx - cx) ** 2 + (yy - cy) ** 2 > 41 ** 2].max()), 0.0, f"frame {f}")
            self.assertGreater(float(got[int(cy), int(cx)]), 0.9)

    def fake_requests(self) -> list[dict]:
        with open(os.path.join(self.dir, "fake.log")) as f:
            return [json.loads(line) for line in f]

    def test_follow_empty_chunk_retry(self) -> None:
        """Decision 87 with the resident server: an empty chunk is retried at half length on the same server
        (kept for one more request), which then unloads; found / still empty in the record and on stderr."""
        inp = os.path.join(self.dir, "pan.ltxa")
        self.pan_clip(inp, n=50, empty_first=0)
        setup = self.real_setup()
        args = [a for a in self.job_args(inp, *setup, "--roi-follow", "--hold", "1") if a != "--dummy"]
        log = os.path.join(self.dir, "fake.log")
        for over, found in (("30", True), ("10", False)):
            env = dict(self.env, LTXAG_DUMMY_EMPTY_OVER=over, FAKE_LOG=log)
            rc, out, err = self.run_cli(*args, "--overwrite", env=env)
            self.assertEqual(rc, 0, err)
            rec = json.loads(out[-1])
            self.assertEqual(rec["chunks"], [[0, 33, 1], [17, 33, 1]])
            self.assertEqual(rec["retried_chunks"], [[1, 1001, 1033, found], [2, 1018, 1050, found]])
            self.assertEqual(rec["empty_chunks"], [] if found else [[1, 1001, 1033], [2, 1018, 1050]])
            self.assertIn("warning: Chunk 1 (frames 1001-1033) came back empty; retried at half length: "
                          + ("found." if found else "still empty."), err)
            self.assertEqual(len(rec["empty_frames"]), 0 if found else 50)
            reqs = self.fake_requests()
            self.assertEqual(len(reqs), 2)
            self.assertEqual(reqs[0]["pid"], reqs[1]["pid"])  # the same server: no reload for the retry
            self.assertEqual((reqs[0]["unload"], reqs[1]["unload"]), (False, True))
            self.assertEqual(reqs[1]["chunks"], [[0, 25], [8, 25], [17, 25], [25, 25]])
            self.assertFalse(os.path.exists(os.path.join(self.state, "run", "worker.sock.json")))
            self.assertEqual(descendants_alive(self.state), [])
            os.unlink(log)
        # Nothing empty: the kept server gets one request without chunks that only unloads it.
        rc, out, err = self.run_cli(*args, "--overwrite", env=dict(self.env, FAKE_LOG=log))
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(out[-1])["retried_chunks"], [])
        reqs = self.fake_requests()
        self.assertEqual([(r["chunks"], r["unload"]) for r in reqs][1:], [([], True)])
        self.assertEqual(reqs[0]["pid"], reqs[1]["pid"])
        self.assertEqual(descendants_alive(self.state), [])

    def test_follow_ab_script(self) -> None:
        """tools/follow_ab.py with --dummy: PNG16 RGBA source + reference, Fixed vs Follow at 33 frames, scored."""
        tool = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "follow_ab.py")
        frames, centres = self.pan_clip(os.path.join(self.dir, "pan.ltxa"), n=40, w=768, h=320, empty_first=3)
        src, ref = os.path.join(self.dir, "src"), os.path.join(self.dir, "ref")
        os.makedirs(src)
        os.makedirs(ref)
        yy, xx = np.mgrid[0:320, 0:768]

        def png16(path: str, px: np.ndarray) -> None:  # 16-bit RGBA or grey, filter 1 (Sub) on odd rows
            h, w, c = px.shape
            v = np.round(np.clip(px, 0, 1) * 65535).astype(">u2").view(np.uint8).reshape(h, w * c * 2)
            rows = []
            for y in range(h):
                if y % 2:
                    sub = v[y].astype(np.int32)
                    sub[c * 2:] -= v[y, :-c * 2]
                    rows.append(b"\x01" + (sub & 0xFF).astype(np.uint8).tobytes())
                else:
                    rows.append(b"\x00" + v[y].tobytes())

            def chunk(kind: bytes, data: bytes) -> bytes:
                return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

            ctype = {1: 0, 3: 2, 4: 6}[c]
            with open(path, "wb") as f:
                f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, ctype, 0, 0, 0))
                        + chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b""))

        for f in range(40):
            png16(os.path.join(src, f"plate_v1.{2001 + f:04d}.png"), frames[f].astype(np.float32))
            cx, cy = centres[f]
            png16(os.path.join(ref, f"ref.{2001 + f}.png"), ((xx - cx) ** 2 + (yy - cy) ** 2 < 30 ** 2)[..., None]
                  .astype(np.float32))
        work = os.path.join(self.dir, "ab")
        p = subprocess.run([PY, tool, "--src", src, "--ref", ref, "--ltxag-run", RUN, "--state-dir", self.state,
                            "--work", work, "--chunks", "33", "--dummy", "--job-python", PY],
                           capture_output=True, text=True, env=self.env, timeout=300)
        self.assertEqual(p.returncode, 0, p.stderr)
        res = json.loads(slurp(os.path.join(work, "follow_ab.json"), "r"))
        self.assertEqual((res["frames"], res["first"], res["width"]), (40, 2001, 768))
        runs = {r["mode"]: r for r in res["runs"]}
        self.assertEqual(set(runs), {"fixed", "follow"})
        self.assertTrue(runs["follow"]["record"]["settings"]["roi_follow"])
        self.assertEqual(runs["follow"]["record"]["skipped_frames"], [2001, 2002, 2003])
        for mode, r in runs.items():
            self.assertEqual(r["record"]["state"], "done", mode)
            sc = r["score"]
            self.assertEqual(len(sc["per_frame"]), 40)
            self.assertIsNone(sc["per_frame"][0]["mae"])  # empty alpha: no scoring region
            # The dummy's matte is the picture's luminance: the white disc scores IoU ~1 inside the ROI.
            self.assertGreater(sc["mean_iou"], 0.95, mode)
            self.assertEqual(len(sc["per_chunk"]), len(r["record"]["chunks"]))
        self.assertIn("follow 33", slurp(os.path.join(work, "follow_ab.txt"), "r"))

    def test_formats_and_limit(self) -> None:
        inp = os.path.join(self.dir, "in.ltxa")
        frames = write_ltxa(inp, 320, 200, 9, 4)
        rc, out, err = self.run_cli(*self.job_args(inp, "--format", "png16", "--limit", "--hold", "1"))
        self.assertEqual(rc, 0, err)
        box = json.loads(out[-1])["roi"]
        want = dummy_matte(frames, box) * frames[..., 3].astype(np.float32)
        np.testing.assert_allclose(read_png16(os.path.join(self.out, "m.1005.png")), want[4], atol=2e-3)
        rc, out, err = self.run_cli(*self.job_args(inp, "--format", "exr", "--roi", "none", "--hold", "1"))
        self.assertEqual(rc, 0, err)
        self.assertIsNone(json.loads(out[-1])["roi"])
        want = dummy_matte(frames, (0, 0, 320, 200))
        np.testing.assert_allclose(read_exr_a(os.path.join(self.out, "m.1003.exr")), want[2], atol=1e-3)

    def test_overwrite_refused(self) -> None:
        inp = os.path.join(self.dir, "in.ltxa")
        write_ltxa(inp, 64, 48, 3, 3)
        os.makedirs(self.out)
        keep = os.path.join(self.out, "m.1002.matte")
        with open(keep, "w") as f:
            f.write("old")
        rc, out, _ = self.run_cli(*self.job_args(inp))
        self.assertEqual(rc, 4)
        self.assertEqual(slurp(keep, "r"), "old")
        self.assertEqual(os.listdir(self.out), ["m.1002.matte"])
        self.assertTrue(any(line.startswith("ltxag error exists") for line in out))
        rc, out, err = self.run_cli(*self.job_args(inp, "--overwrite"))
        self.assertEqual(rc, 0, err)
        self.assertEqual(len(os.listdir(self.out)), 3)

    def test_refused_memory(self) -> None:
        inp = os.path.join(self.dir, "in.ltxa")
        write_ltxa(inp, 64, 48, 3, 3)
        env = dict(self.env, LTXAG_TEST_VRAM_GB="6,8")
        rc, out, _ = self.run_cli(*self.job_args(inp, "--memory", "fast", "--precision", "bf16"), env=env)
        self.assertEqual(rc, 3)
        rec = json.loads(out[-1])
        self.assertEqual(rec["state"], "refused")
        self.assertIn("GPU memory", rec["message"])
        self.assertFalse(os.path.exists(self.out) and os.listdir(self.out))

    def test_worker_failure(self) -> None:
        inp = os.path.join(self.dir, "in.ltxa")
        write_ltxa(inp, 64, 48, 3, 3)
        rc, out, _ = self.run_cli(*self.job_args(inp, "--dummy-simulate", "oom"))
        self.assertEqual(rc, 1)
        self.assertTrue(any(line.startswith("ltxag error oom") for line in out), out)
        self.assertEqual(json.loads(out[-1])["state"], "failed")
        self.assertEqual(os.listdir(self.out), [])

    def test_home_not_used(self) -> None:
        """Every path comes from the flags or the state folder: a missing or unreadable HOME works, and an
        empty one stays empty (nothing is read or written there, by the CLI or its children)."""
        inp = os.path.join(self.dir, "in.ltxa")
        write_ltxa(inp, 64, 48, 3, 4)
        unreadable = os.path.join(self.dir, "noread")
        os.makedirs(unreadable)
        os.chmod(unreadable, 0)
        empty = os.path.join(self.dir, "emptyhome")
        os.makedirs(empty)
        try:
            for home in ("/nonexistent/home", unreadable, empty):
                env = dict(self.env, HOME=home)
                rc, out, err = self.run_cli(*self.job_args(inp, "--overwrite"), env=env)
                self.assertEqual(rc, 0, (home, err))
            self.assertEqual(os.listdir(empty), [])
        finally:
            os.chmod(unreadable, 0o755)

    def test_sigterm_leaves_nothing(self) -> None:
        inp = os.path.join(self.dir, "in.ltxa")
        write_ltxa(inp, 128, 96, 60, 3)
        p = subprocess.Popen([RUN, *self.job_args(inp, "--dummy-seconds", "60", "--chunk", "quarter", "--hold", "1")],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=self.env)
        deadline = time.time() + 30
        while time.time() < deadline:  # wait until the dummy worker runs
            if any("dummy_worker.py" in d for d in descendants_alive(self.state)):
                break
            time.sleep(0.1)
        self.assertTrue(any("dummy_worker.py" in d for d in descendants_alive(self.state)))
        time.sleep(0.5)
        p.send_signal(signal.SIGTERM)
        out, _ = p.communicate(timeout=60)
        self.assertEqual(p.returncode, 143)
        rec = json.loads(out.splitlines()[-1])
        self.assertEqual(rec["state"], "cancelled")
        self.assertEqual(descendants_alive(self.state), [])
        self.assertEqual(os.listdir(self.out), [])
        self.assertEqual(os.listdir(os.path.join(self.state, "staging")), [])
        self.assertEqual(os.listdir(os.path.join(self.state, "cache")), [])


if __name__ == "__main__":
    unittest.main()

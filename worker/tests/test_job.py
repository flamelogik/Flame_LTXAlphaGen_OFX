"""Runs job.py end to end (no UI) on a staged input, as the OFX Process button would."""

import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER_DIR = os.path.join(HERE, "..")
sys.path.insert(0, WORKER_DIR)

from ltxag_worker import cache, transport  # noqa: E402

# The plugin's staging folder (decision 64): /dev/shm on Linux, a temp folder elsewhere.
STAGING = "/dev/shm" if sys.platform == "linux" else tempfile.gettempdir()


def stage(job_id, frames):
    n, h, w, _ = frames.shape
    path = f"{STAGING}/ltxag_job_{job_id}_in.bin"
    with open(path, "wb") as f:
        f.write(transport.HEADER.pack(transport.IN_MAGIC, transport.VERSION, w, h, n, 3))
        frames.astype("<f2").tofile(f)
    return path


def luma(frames):
    f = frames.astype(np.float32)
    return np.clip(f[..., 0] * 0.2126 + f[..., 1] * 0.7152 + f[..., 2] * 0.0722, 0, 1)


class JobTest(unittest.TestCase):
    def run_job(self, root, frames, chunks, contrib, simulate="none", **extra):
        job_id = f"test-{os.getpid()}-{simulate}"
        n = frames.shape[0]
        keys = [f"{simulate[:2]}{i:014x}" for i in range(n)]
        manifest = {
            "job_id": job_id, "input": stage(job_id, frames), "width": frames.shape[2],
            "height": frames.shape[1], "frames": n, "chunks": chunks, "frame_keys": keys,
            "contrib": contrib, "cache_root": root,
            "worker": os.path.join(WORKER_DIR, "dummy_worker.py"), "seconds": 0.1,
            "simulate": simulate, "precision": "bf16", "title": "test", **extra,
        }
        mpath = f"{STAGING}/ltxag_job_{job_id}.json"
        with open(mpath, "w") as f:
            json.dump(manifest, f)
        env = dict(os.environ, HOME=root)  # keep test logs out of the user's real log
        rc = subprocess.run([sys.executable, "-I", "-B", os.path.join(WORKER_DIR, "job.py"), mpath,
                             "--no-ui"], timeout=60, env=env).returncode
        self.assertTrue(os.path.exists(os.path.join(root, ".cache/ltx-alphagen/logs/ltx-alphagen.log")))
        leftovers = [p for p in os.listdir(STAGING) if p.startswith(f"ltxag_job_{job_id}")]
        self.assertEqual(leftovers, [], "job must clean up its staged files")
        self.assertEqual(os.listdir(os.path.join(root, "pending")), [], "pending markers left")
        with open(os.path.join(root, "jobs", job_id + ".json")) as f:
            return rc, keys, json.load(f)

    def test_two_chunks_blended(self):
        rng = np.random.default_rng(0)
        frames = rng.random((12, 5, 7, 3)).astype(np.float16)
        # Two chunks overlapping on frames 4..7; frames 5 and 6 crossfade.
        chunks = [[0, 8], [4, 8]]
        contrib = [[[0, 1.0]]] * 5 + [[[0, 0.75], [1, 0.25]], [[0, 0.25], [1, 0.75]]] + [[[1, 1.0]]] * 5
        with tempfile.TemporaryDirectory() as root:
            rc, keys, status = self.run_job(root, frames, chunks, contrib)
            self.assertEqual((rc, status["state"]), (0, "done"), status)
            self.assertEqual((status["chunks_done"], status["chunks"], status["frames_done"]), (2, 2, 12))
            # Not started by Flame: no refresh marker (the hook would step a live Flame's frame).
            self.assertFalse(os.path.exists(os.path.join(root, ".cache/ltx-alphagen/run/refresh")))
            want = luma(frames)
            for i, k in enumerate(keys):
                with open(cache.matte_path(root, k), "rb") as f:
                    hdr = transport.HEADER.unpack(f.read(transport.HEADER.size))
                    got = np.fromfile(f, dtype="<f2").reshape(5, 7)
                self.assertEqual(hdr, (transport.OUT_MAGIC, 1, 7, 5, 1, 1))
                np.testing.assert_allclose(got, want[i], atol=2e-3)

    def test_empty_chunk_warning(self):
        # Decision 86: chunk 2 sees only black frames (the dummy's matte = luminance = 0): a WARN, the status
        # names it in frame numbers as the user sees them, and the job still counts as done.
        rng = np.random.default_rng(3)
        frames = rng.random((12, 5, 7, 3)).astype(np.float16)
        frames[4:] = 0
        chunks = [[0, 8], [4, 8]]
        contrib = [[[0, 1.0]]] * 5 + [[[0, 0.75], [1, 0.25]], [[0, 0.25], [1, 0.75]]] + [[[1, 1.0]]] * 5
        for extra, span, tip in (({}, [5, 12], "or Reverse."),
                                 ({"reverse": True, "first_frame": 1001}, [1001, 1008], "or Reverse off.")):
            with tempfile.TemporaryDirectory() as root:
                rc, keys, status = self.run_job(root, frames, chunks, contrib, **extra)
                self.assertEqual((rc, status["state"]), (0, "done"), status)
                self.assertEqual(status["empty_chunks"], [[2] + span])
                self.assertEqual(status["warning"], f"Chunk 2 (frames {span[0]}-{span[1]}) came back empty: try a "
                                                    f"shorter Chunk Size, a tighter ROI, {tip}")
                with open(os.path.join(root, ".cache/ltx-alphagen/logs/ltx-alphagen.log")) as f:
                    self.assertIn(f"chunk 2/2 (frames {span[0]}-{span[1]}) came back empty", f.read())
        with tempfile.TemporaryDirectory() as root:  # nothing empty: no new fields
            rc, keys, status = self.run_job(root, rng.random((12, 5, 7, 3)).astype(np.float16), chunks, contrib)
            self.assertEqual(status["state"], "done")
            self.assertNotIn("warning", status)
            self.assertNotIn("empty_chunks", status)
        self.assertEqual(self.job_module().empty_warning([[1, 1, 73], [3, 120, 160]], False),
                         "Chunks 1 (frames 1-73), 3 (frames 120-160) came back empty: try a shorter Chunk Size, "
                         "a tighter ROI, or Reverse.")

    @staticmethod
    def job_module():
        import job

        return job

    def read_matte(self, root, key, h, w):
        with open(cache.matte_path(root, key), "rb") as f:
            hdr = transport.HEADER.unpack(f.read(transport.HEADER.size))
            self.assertEqual(hdr[2:5], (w, h, 1))
            return np.fromfile(f, dtype="<f2").reshape(h, w).astype(np.float32)

    def test_roi_crop_is_pasted_into_black_full_frames(self):
        rng = np.random.default_rng(1)
        crop = rng.random((6, 4, 5, 3)).astype(np.float16)  # staged crop: 5x4 at x=3, y=2
        with tempfile.TemporaryDirectory() as root:
            rc, keys, status = self.run_job(root, crop, [[0, 6]], [[[0, 1.0]]] * 6,
                                            full_width=12, full_height=9, roi=[3, 2, 5, 4])
            self.assertEqual((rc, status["state"]), (0, "done"), status)
            want = luma(crop)
            for i, k in enumerate(keys):
                got = self.read_matte(root, k, 9, 12)
                np.testing.assert_allclose(got[2:6, 3:8], want[i], atol=2e-3)
                got[2:6, 3:8] = 0
                self.assertEqual(float(got.max()), 0.0, "outside the ROI must be black")

    def test_flow_merge_runs_end_to_end(self):
        # The dummy worker mattes the same frame identically in both chunks, so the flow merge
        # must reproduce it (the morph itself is covered by test_morph.py).
        rng = np.random.default_rng(2)
        frames = rng.random((12, 40, 56, 3)).astype(np.float16)
        chunks = [[0, 8], [4, 8]]
        contrib = [[[0, 1.0]]] * 5 + [[[0, 0.75], [1, 0.25]], [[0, 0.25], [1, 0.75]]] + [[[1, 1.0]]] * 5
        with tempfile.TemporaryDirectory() as root:
            rc, keys, status = self.run_job(root, frames, chunks, contrib, merge="flow")
            self.assertEqual((rc, status["state"]), (0, "done"), status)
            want = luma(frames)
            for i, k in enumerate(keys):
                np.testing.assert_allclose(self.read_matte(root, k, 40, 56), want[i], atol=2e-3)

    def test_oom_reports_failure_and_cleans_up(self):
        frames = np.zeros((3, 4, 4, 3), np.float16)
        with tempfile.TemporaryDirectory() as root:
            rc, keys, status = self.run_job(root, frames, [[0, 3]], [[[0, 1.0]]] * 3, "oom")
            self.assertEqual(rc, 1)
            self.assertEqual(status["state"], "failed")
            self.assertIn("oom", status["message"])
            self.assertFalse(os.path.exists(cache.matte_path(root, keys[0])))

    def test_crash_reports_signal(self):
        frames = np.zeros((3, 4, 4, 3), np.float16)
        with tempfile.TemporaryDirectory() as root:
            rc, _, status = self.run_job(root, frames, [[0, 3]], [[[0, 1.0]]] * 3, "crash")
            self.assertEqual((rc, status["state"]), (1, "failed"))
            self.assertIn("signal 11", status["message"])


class TrackerTest(unittest.TestCase):
    """Progress line and time-left estimate from stage/step events (fake clock)."""

    def setUp(self):
        import job

        self.job = job
        self.now = 1000.0
        patcher = mock.patch.object(job.time, "time", lambda: self.now)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_held_chunks_cost_model_frames(self):
        # Decision 75: a 37-frame 4x chunk (145 model frames) costs as much as a 145-frame 1x one.
        t = self.job.Tracker([[0, 145], [140, 37]], 177, [1, 4])
        self.assertEqual(t.cost, [145, 145])
        t.on_stage(0, "preparing")
        self.now += 4
        t.on_stage(0, "denoising")
        for k in (1, 2):
            self.now += 10
            t.on_step(0, k, 8)
        frac, text = t.render()
        self.assertAlmostEqual(frac, (0.05 + 0.85 * 2 / 8) * 145 / 290)
        self.assertIn("about 2:52 left", text)  # as two equal chunks: 74 s + 98 s
        t.on_chunk_done(0)
        t.on_stage(1, "preparing")
        self.assertIn("Chunk 2/2 · frames 141–177 of 177 · 4x hold · preparing", t.render()[1])

    def test_line_and_estimate(self):
        t = self.job.Tracker([[0, 145], [120, 145]], 265)
        self.assertEqual(t.render(), (0.0, "Starting the worker · 0:00 elapsed"))
        self.now += 5
        t.on_stage(0, "converting")
        self.now += 4
        t.on_stage(0, "denoising")
        frac, text = t.render()
        self.assertIn("Chunk 1/2 · frames 1–145 of 265 · starting · 0:09 elapsed · estimating time left", text)
        self.now += 16  # step 1 includes the transformer build: not used for the rate
        t.on_step(0, 1, 8)
        self.assertIn("estimating time left", t.render()[1])
        self.now += 10
        t.on_step(0, 2, 8)
        frac, text = t.render()
        self.assertIn("step 2/8", text)
        # left: 6 steps x 10 s + decode 1.4 x 10 s, then chunk 2: 4 s + 80 s + 14 s = 74 + 98 = 172 s
        self.assertIn("about 2:52 left", text)
        self.assertAlmostEqual(frac, (0.05 + 0.85 * 2 / 8) * 145 / 290)
        for k in range(3, 9):
            self.now += 10
            t.on_step(0, k, 8)
        t.on_stage(0, "decoding")
        self.now += 20  # the real decode took 20 s: chunk 2 uses that
        t.on_chunk_done(0)
        t.on_stage(1, "preparing")
        frac, text = t.render()
        self.assertIn("Chunk 2/2 · frames 121–265 of 265 · preparing", text)
        self.assertIn("about 1:44 left", text)  # 4 + 80 + 20
        self.assertAlmostEqual(frac, 0.5)

    def test_frame_numbers_reverse_and_range(self):
        # Decisions 84/85: staged frame 0 is the run's last frame with reverse; first_frame moves the numbers.
        number = self.job.frame_number({"frames": 124, "reverse": True, "first_frame": 37})
        t = self.job.Tracker([[0, 73], [61, 63]], 124, None, number)
        t.on_stage(1, "preparing")
        self.assertIn("Chunk 2/2 · frames 99–37 of 124 · preparing", t.render()[1])
        self.assertEqual([self.job.frame_number({"frames": 10})(f) for f in (0, 9)], [1, 10])


class RefreshMarkerTest(unittest.TestCase):
    def test_marker_only_for_flame(self):
        import job

        self.assertFalse(job.started_by_flame(os.getpid()))  # this test runs in python, not flame
        self.assertFalse(job.started_by_flame(0))
        with tempfile.TemporaryDirectory() as home, mock.patch.object(job, "REFRESH_DIR", os.path.join(home, "r")):
            job.signal_refresh("j1", "n1", "done")
            with open(os.path.join(home, "r", "j1.json")) as f:
                self.assertEqual(json.load(f)["node_id"], "n1")


class VramRecordTest(unittest.TestCase):
    def test_csv_row(self):
        import job

        with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"HOME": home}):
            m = {"job_id": "j1", "precision": "fp8", "width": 1920, "height": 1080, "chunks": [[0, 145]],
                 "unload": False, "vram": {"estimate_gb": 43.8, "free_gb": 89.7, "resident_gb": 0.0,
                                           "reserve_gb": 2.7, "model_w": 1920, "model_h": 1088,
                                           "model_frames": 145, "warned": True, "total_gb": 95.59,
                                           "gpu": "NVIDIA RTX PRO 6000", "driver": "580.159.04"}}
            job.record_vram(m, "vram 49.80 39.50 40.10 0.00 2.13.0+cu132", "done")
            with open(os.path.join(home, ".cache/ltx-alphagen/logs/vram_stats.csv")) as f:
                rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["used_gb"], rows[0]["estimate_gb"], rows[0]["warned"], rows[0]["resident"]),
                         ("39.9", "43.8", "1", "1"))
        self.assertEqual((rows[0]["gpu"], rows[0]["total_gb"], rows[0]["driver"], rows[0]["torch"]),
                         ("NVIDIA RTX PRO 6000", "95.59", "580.159.04", "2.13.0+cu132"))


if __name__ == "__main__":
    unittest.main()

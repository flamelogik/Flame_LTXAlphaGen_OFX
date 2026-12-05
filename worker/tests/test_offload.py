"""Weight offload (decision 82): the worker's mode rules, the resident restart rule, the teardown of
a kept streaming wrapper, and job.py's plumbing. Host-free: no torch, no model."""

import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER_DIR = os.path.join(HERE, "..")
sys.path.insert(0, WORKER_DIR)
sys.path.insert(0, HERE)

import ltx_worker  # noqa: E402
from test_job import STAGING, stage  # noqa: E402


class OffloadModeTest(unittest.TestCase):
    def test_rules(self):
        said = []

        def emit(*parts):
            said.append(" ".join(str(p) for p in parts))

        self.assertEqual(ltx_worker.offload_for("cuda", "bf16", "off", emit), "off")
        self.assertEqual(ltx_worker.offload_for("cuda", "fp8", "ram", emit), "ram")
        self.assertEqual(ltx_worker.offload_for("cuda", "fp8", "disk", emit), "disk")
        with self.assertRaises(ValueError):  # fp8 only, no silent change (decision 34)
            ltx_worker.offload_for("cuda", "bf16", "ram", emit)
        with self.assertRaises(ValueError):
            ltx_worker.offload_for("cuda", "fp8", "gpu", emit)
        self.assertEqual(said, [])
        # macOS / MPS: ignored, and said so.
        self.assertEqual(ltx_worker.offload_for("mps", "bf16", "ram", emit), "off")
        self.assertIn("CUDA only", said[-1])

    def test_request_matches_restarts_on_offload_or_cap(self):
        a = types.SimpleNamespace(precision="fp8", model_dir="/m", offload="ram", sim_vram_gb=0.0)
        req = {"precision": "fp8", "model_dir": "/m", "offload": "ram"}
        self.assertTrue(ltx_worker.request_matches(req, a))
        self.assertFalse(ltx_worker.request_matches({**req, "offload": "disk"}, a))
        self.assertFalse(ltx_worker.request_matches({**req, "offload": "off"}, a))
        self.assertFalse(ltx_worker.request_matches({**req, "sim_vram_gb": 12.0}, a))
        self.assertFalse(ltx_worker.request_matches({**req, "precision": "bf16"}, a))
        # Requests from before 82 (no offload key) mean "off".
        off = types.SimpleNamespace(precision="fp8", model_dir="/m", offload="off", sim_vram_gb=0.0)
        self.assertTrue(ltx_worker.request_matches({"precision": "fp8", "model_dir": "/m"}, off))

    def test_sim_vram_from_env(self):
        with mock.patch.dict(os.environ, {"LTXAG_SIM_VRAM_GB": "12"}):
            self.assertEqual(ltx_worker.sim_vram_from_env(), 12.0)
        with mock.patch.dict(os.environ, {"LTXAG_SIM_VRAM_GB": "junk"}):
            self.assertEqual(ltx_worker.sim_vram_from_env(), 0.0)
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(ltx_worker.sim_vram_from_env(), 0.0)

    def test_drop_tears_down_a_kept_streaming_wrapper(self):
        calls = []
        wrapper = types.SimpleNamespace(teardown=lambda: calls.append("teardown"),
                                        dispose=lambda: calls.append("dispose"))
        eng = types.SimpleNamespace(_transformer=types.SimpleNamespace(velocity_model=wrapper),
                                    _transformer_key=("ckpt", (), True),
                                    accel=types.SimpleNamespace(empty_cache=lambda: calls.append("empty")))
        ltx_worker.Engine.drop_transformer(eng)
        self.assertEqual(calls, ["teardown", "dispose", "empty"])
        self.assertIsNone(eng._transformer)
        # A plain (GPU-only) transformer has no teardown: just dropped.
        calls.clear()
        eng._transformer = types.SimpleNamespace(velocity_model=object())
        ltx_worker.Engine.drop_transformer(eng)
        self.assertEqual(calls, ["empty"])

    def test_host_rss(self):
        self.assertGreater(ltx_worker.host_rss_gb(), 0.0)


class JobOffloadTest(unittest.TestCase):
    def test_offload_reaches_the_worker_and_the_csv(self):
        job_id = f"test-{os.getpid()}-offload"
        frames = np.random.default_rng(0).random((5, 4, 6, 3)).astype(np.float16)
        with tempfile.TemporaryDirectory() as root:
            manifest = {
                "job_id": job_id, "input": stage(job_id, frames), "width": 6, "height": 4, "frames": 5,
                "chunks": [[0, 5]], "frame_keys": [f"of{i:014x}" for i in range(5)],
                "contrib": [[[0, 1.0]]] * 5, "cache_root": root,
                "worker": os.path.join(WORKER_DIR, "dummy_worker.py"), "seconds": 0.1, "simulate": "none",
                "precision": "fp8", "offload": "ram", "sim_vram_gb": 12.0, "title": "test",
                "vram": {"estimate_gb": 9.0, "free_gb": 20.0, "resident_gb": 0.0},
            }
            mpath = f"{STAGING}/ltxag_job_{job_id}.json"
            with open(mpath, "w") as f:
                json.dump(manifest, f)
            env = dict(os.environ, HOME=root)
            rc = subprocess.run([sys.executable, "-I", "-B", os.path.join(WORKER_DIR, "job.py"), mpath, "--no-ui"],
                                timeout=60, env=env).returncode
            self.assertEqual(rc, 0)
            with open(os.path.join(root, ".cache/ltx-alphagen/logs/ltx-alphagen.log")) as f:
                text = f.read()
            self.assertIn("--offload ram", text)        # the worker command
            self.assertIn("offload=ram", text)          # the dummy's own report
            self.assertIn("sim_vram_gb=12.0", text)     # job.py's start line

    def test_csv_marks_offload_runs(self):
        import job

        with tempfile.TemporaryDirectory() as root, mock.patch.object(job, "log_path",
                                                                       lambda: os.path.join(root, "x.log")):
            m = {"job_id": "j", "precision": "fp8", "offload": "disk", "vram": {"estimate_gb": 9.0, "free_gb": 20.0}}
            job.record_vram(m, "vram 11.0 8.0 9.0 0.0 2.13", "done")
            with open(os.path.join(root, "vram_stats.csv")) as f:
                self.assertIn("fp8+offload-disk", f.read())


if __name__ == "__main__":
    unittest.main()

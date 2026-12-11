"""Weight offload (decision 82): the worker's mode rules, the resident restart rule, the teardown of
a kept streaming wrapper, and job.py's plumbing. Host-free: no torch, no model."""

import json
import os
import subprocess
import sys
import tempfile
import time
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
        a = types.SimpleNamespace(precision="fp8", model_dir="/m", offload="ram", sim_vram_gb=0.0,
                                  rebuild_transformer=False)
        req = {"precision": "fp8", "model_dir": "/m", "offload": "ram"}
        self.assertTrue(ltx_worker.request_matches(req, a))
        self.assertFalse(ltx_worker.request_matches({**req, "offload": "disk"}, a))
        self.assertFalse(ltx_worker.request_matches({**req, "offload": "off"}, a))
        self.assertFalse(ltx_worker.request_matches({**req, "sim_vram_gb": 12.0}, a))
        self.assertFalse(ltx_worker.request_matches({**req, "precision": "bf16"}, a))
        # Requests from before 82 (no offload key) mean "off".
        off = types.SimpleNamespace(precision="fp8", model_dir="/m", offload="off", sim_vram_gb=0.0,
                                    rebuild_transformer=True)
        self.assertTrue(ltx_worker.request_matches({"precision": "fp8", "model_dir": "/m"}, off))
        # A request that rebuilds per chunk (55: GPU-only, Unload on) restarts a keeping server.
        self.assertFalse(ltx_worker.request_matches({**req, "rebuild_transformer": True}, a))
        self.assertTrue(ltx_worker.request_matches({**req, "rebuild_transformer": False}, a))

    def _engine(self, refuse_default: bool, native: bool = False):
        calls, said = [], []

        def stream_chunks(**kw):
            calls.append(kw)
            if refuse_default and "tiling_config" not in kw:
                raise ValueError(ltx_worker.NO_DECODE_TILE + " under the memory budget: ...")
            return iter(["chunk"]), 33, kw.get("tiling_config")

        tile = types.SimpleNamespace(frames=types.SimpleNamespace(tile_size=40), height=types.SimpleNamespace(
            tile_size=544), width=types.SimpleNamespace(tile_size=960))
        eng = types.SimpleNamespace(pipeline=types.SimpleNamespace(stream_chunks=stream_chunks),
                                    native_decode_plan=native, accel=types.SimpleNamespace(free_gb=lambda: 9.5),
                                    native_decode_tiling=lambda w, h, f: calls.append(("plan", w, h, f)) or tile,
                                    _transformer=None, offload="off", _release_chunk=False)
        eng._stream_planned = lambda *a: ltx_worker.Engine._stream_planned(eng, *a)
        return eng, calls, said, tile

    def test_decode_plan_default_untouched(self):
        # A run that fits upstream's default plan gets exactly the old call: no tiling_config (GPU-only
        # mattes stay bit-identical).
        eng, calls, said, _ = self._engine(refuse_default=False)
        ltx_worker.Engine.stream(eng, {"height": 2176, "width": 3840}, 1920, 1088, 33, "chunk 1/1",
                                 lambda *p: said.append(p))
        self.assertEqual(calls, [{"height": 2176, "width": 3840}])
        self.assertEqual(said, [])

    def test_decode_plan_native_fallback(self):
        eng, calls, said, tile = self._engine(refuse_default=True)
        ltx_worker.Engine.stream(eng, {"height": 2176, "width": 3840}, 1920, 1088, 33, "chunk 1/1",
                                 lambda *p: said.append(" ".join(map(str, p))))
        self.assertEqual(calls[1], ("plan", 1920, 1088, 33))  # planned for the native size
        self.assertIs(calls[2]["tiling_config"], tile)
        self.assertEqual(calls[2]["height"], 2176)  # the request itself is unchanged
        self.assertIn("planned for the native 1920x1088", said[0])
        # Other ValueErrors are not swallowed.
        eng.pipeline.stream_chunks = lambda **kw: (_ for _ in ()).throw(ValueError("something else"))
        with self.assertRaises(ValueError):
            ltx_worker.Engine.stream(eng, {}, 1, 1, 9, "c", lambda *p: None)
        # A/B flag: the native plan from the start.
        eng, calls, said, tile = self._engine(refuse_default=False, native=True)
        ltx_worker.Engine.stream(eng, {}, 640, 352, 33, "c", lambda *p: None)
        self.assertEqual(len(calls), 2)
        self.assertIs(calls[1]["tiling_config"], tile)

    def test_retry_without_the_wrapper_when_refused(self):
        # Safety net (82): even the native plan finds no tile while the offload wrapper is held. The
        # refusal is raised in stream_chunks' eager set-up, before any denoising, so the chunk is retried
        # once with the wrapper released.
        said, events = [], []
        eng, calls, _, tile = self._engine(refuse_default=True)

        def plan(w, h, f):
            calls.append(("plan", w, h, f))
            if eng._transformer is not None:
                raise ValueError(ltx_worker.NO_DECODE_TILE + " under the memory budget: ...")
            return tile

        eng.native_decode_tiling = plan
        eng._transformer, eng.offload = object(), "ram"
        eng.drop_transformer = lambda: events.append("drop") or setattr(eng, "_transformer", None)
        out = ltx_worker.Engine.stream(eng, {"height": 2176}, 1920, 1088, 33, "chunk 2/2",
                                       lambda *p: said.append(" ".join(map(str, p))))
        self.assertEqual(list(out), ["chunk"])
        self.assertEqual(events, ["drop"])
        self.assertTrue(eng._release_chunk)  # resident_ctx then runs upstream's build/teardown
        self.assertIs(calls[-1]["tiling_config"], tile)
        self.assertIn("released for this chunk", said[0])
        # Only once: refused again without the wrapper = too_large, as before.
        eng, calls, _, _ = self._engine(refuse_default=True)
        eng.native_decode_tiling = lambda w, h, f: (_ for _ in ()).throw(ValueError(ltx_worker.NO_DECODE_TILE))
        eng._transformer, eng.offload = object(), "ram"
        eng.drop_transformer = lambda: setattr(eng, "_transformer", None)
        with self.assertRaises(ValueError):
            ltx_worker.Engine.stream(eng, {}, 1920, 1088, 33, "c", lambda *p: None)
        # No wrapper held (GPU-only, or already released): no retry.
        for offload, held in (("off", object()), ("ram", None)):
            eng, calls, _, _ = self._engine(refuse_default=True)
            eng.native_decode_tiling = lambda w, h, f: (_ for _ in ()).throw(ValueError(ltx_worker.NO_DECODE_TILE))
            eng._transformer, eng.offload = held, offload
            eng.drop_transformer = lambda: self.fail("dropped")
            with self.assertRaises(ValueError):
                ltx_worker.Engine.stream(eng, {}, 1920, 1088, 33, "c", lambda *p: None)

    def _release(self, free_gb, held, floor_gb=3.0, offload="ram", kind="cuda", keeps=True, wrapper_gb=2.4):
        asked = []

        def plan(w, h, f, free_bytes=None):
            asked.append(round(free_bytes / 2**30, 3))
            if free_bytes < floor_gb * 2**30:
                raise ValueError(ltx_worker.NO_DECODE_TILE + " under the memory budget: ...")
            return "tile"

        eng = types.SimpleNamespace(_keeps=keeps, offload=offload, accel=types.SimpleNamespace(kind=kind),
                                    pipeline=types.SimpleNamespace(device="cuda:0"), _wrapper_gb=wrapper_gb,
                                    _transformer=object() if held else None, native_decode_tiling=plan)
        devices = types.SimpleNamespace(activation_budget_bytes=lambda dev: int(free_gb * 2**30))
        with mock.patch.dict(sys.modules, {"ltx_core": types.ModuleType("ltx_core"), "ltx_core.devices": devices}):
            return ltx_worker.Engine.release_for_chunk(eng, 1920, 1088, 33), asked

    def test_release_for_chunk_predicts_the_decode_floor(self):
        # Wrapper held: the free budget already excludes it; the decode floor fits -> keep it.
        self.assertEqual(self._release(4.0, held=True), (False, [4.0]))
        # Wrapper held, the floor does not fit next to it -> release for this chunk.
        self.assertEqual(self._release(2.5, held=True), (True, [2.5]))
        # Wrapper not built yet (first chunk, or released before): its size is subtracted first.
        self.assertEqual(self._release(5.0, held=False), (True, [2.6]))
        self.assertEqual(self._release(6.0, held=False, wrapper_gb=2.0), (False, [4.0]))
        # Never asked without offload, on MPS, or when the server rebuilds per chunk anyway (55).
        for kw in ({"offload": "off"}, {"kind": "mps"}, {"keeps": False}):
            self.assertEqual(self._release(0.5, held=True, **kw), (False, []))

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

    def test_rebuild_transformer_value(self):
        # The value job.py sends to the worker (55, 82): per-chunk rebuild only for GPU-only with Unload
        # on; offload keeps the wrapper for the job (Unload on or off), Low Memory included.
        import job

        cases = [({"unload": True, "offload": "off"}, True),
                 ({"unload": False, "offload": "off"}, False),
                 ({"unload": True, "offload": "ram", "memory": "balanced"}, False),
                 ({"unload": True, "offload": "ram", "memory": "low"}, False),
                 ({"unload": True, "offload": "disk", "memory": "low"}, False),
                 ({"unload": False, "offload": "ram", "memory": "low"}, False),
                 ({}, True)]  # an old manifest: Unload on, no offload
        for m, want in cases:
            self.assertEqual(job.rebuild_transformer(m), want, m)

    def test_forced_unload_restarts_a_keeping_server(self):
        # Per-run override (ofx/MEMORY.md): the plugin writes the run's Unload into the manifest. A server
        # left resident by an Unload-off run keeps its transformer; this run's request needs per-chunk
        # rebuilds, so the server restarts (its memory is freed), and it exits after the job.
        import job

        kept = types.SimpleNamespace(precision="fp8", model_dir="/m", offload="off", sim_vram_gb=0.0,
                                     rebuild_transformer=False)
        m = {"precision": "fp8", "model_dir": "/m", "offload": "off", "unload": True}
        req = {**m, "rebuild_transformer": job.rebuild_transformer(m)}
        self.assertFalse(ltx_worker.request_matches(req, kept))
        rebuilding = types.SimpleNamespace(**{**vars(kept), "rebuild_transformer": True})
        self.assertTrue(ltx_worker.request_matches(req, rebuilding))
        # The node's own Unload off (no override): the kept server is reused.
        m_off = {**m, "unload": False}
        self.assertTrue(ltx_worker.request_matches({**m_off, "rebuild_transformer": job.rebuild_transformer(m_off)},
                                                   kept))

    def _resident(self, root, request, delay="1.5"):
        """job.py's ResidentChannel against the fake server (tests/fake_resident.py)."""
        import job

        m = {"worker_socket": os.path.join(root, "run", "worker.sock"), "worker_python": sys.executable,
             "worker": os.path.join(HERE, "fake_resident.py"), "precision": "fp8", "flame_pid": 0}
        stub = types.SimpleNamespace(cancelled=lambda: False, note=lambda *_: None)
        env = {"HOME": root, "FAKE_LOG": os.path.join(root, "fake.log"), "FAKE_EXIT_DELAY": delay}
        with mock.patch.dict(os.environ, env):
            ch = job.ResidentChannel(m, {"precision": "fp8", "offload": "off", **request}, stub, stub)
            lines = []
            while not lines or lines[-1] not in ("done", job.EOF_LINE):
                lines.append(ch.lines.get(timeout=10))
            ch.conn.close()
        return ch, lines

    @staticmethod
    def _wait_exited(*channels):
        # A server that exits after the job still writes its last log line and removes its files: wait
        # for it before the temporary folder goes (macOS: "Directory not empty" otherwise).
        for ch in channels:
            if ch.proc is not None:
                ch.proc.wait(timeout=30)

    @staticmethod
    def _events(root):
        with open(os.path.join(root, "fake.log")) as f:
            return [(w, int(p), float(t)) for w, p, t in (line.split() for line in f)]

    def test_replaced_server_is_gone_before_the_next_loads(self):
        # Run 1: Unload off (server stays). Run 2: Unload on for this run (GPU-only -> rebuild per chunk):
        # the kept server answers "restart"; its exit (1.5 s of releasing memory) must end before the
        # new server starts loading.
        with tempfile.TemporaryDirectory() as root:
            ch1, lines = self._resident(root, {"unload": False, "rebuild_transformer": False})
            self.assertEqual(lines[-1], "done")
            ch2, lines = self._resident(root, {"unload": True, "rebuild_transformer": True})
            self.assertEqual(lines[-1], "done")
            self._wait_exited(ch1, ch2)
            ev = self._events(root)
            first, second = ch1.server_pid, ch2.server_pid
            self.assertNotEqual(first, second)
            exit1 = next(t for w, p, t in ev if w == "exit" and p == first)
            load2 = next(t for w, p, t in ev if w == "load" and p == second)
            self.assertLess(exit1, load2)

    def test_exiting_server_is_waited_for(self):
        # A server that exits after an Unload job is still releasing its memory (info state "exiting")
        # when the next job starts: that job waits for it instead of loading next to it.
        with tempfile.TemporaryDirectory() as root:
            ch1, _ = self._resident(root, {"unload": True, "rebuild_transformer": True}, delay="2")
            ch2, _ = self._resident(root, {"unload": True, "rebuild_transformer": True}, delay="0")
            self._wait_exited(ch1, ch2)
            ev = self._events(root)
            exit1 = next(t for w, p, t in ev if w == "exit" and p == ch1.server_pid)
            load2 = next(t for w, p, t in ev if w == "load" and p == ch2.server_pid)
            self.assertLess(exit1, load2)

    def test_next_job_waits_even_when_the_last_line_is_slow(self):
        # v1.1.0 macOS CI: the server sent "done" before writing "exiting"; a job started in that gap
        # reused a server about to close its socket and waited 900 s. Now "exiting" comes first.
        with tempfile.TemporaryDirectory() as root, mock.patch.dict(os.environ, {"FAKE_DONE_GAP": "0.5"}):
            ch1, _ = self._resident(root, {"unload": True, "rebuild_transformer": True}, delay="1")
            ch2, lines = self._resident(root, {"unload": True, "rebuild_transformer": True}, delay="0")
            self.assertEqual(lines[-1], "done")
            self._wait_exited(ch1, ch2)
            ev = self._events(root)
            exit1 = next(t for w, p, t in ev if w == "exit" and p == ch1.server_pid)
            load2 = next(t for w, p, t in ev if w == "load" and p == ch2.server_pid)
            self.assertLess(exit1, load2)

    def test_real_server_marks_exiting_before_its_last_line(self):
        # The real Server.handle (not the fake): with Unload on, and on a restart, worker.sock.json says
        # "exiting" before the client gets "done" / "restart" (v1.1.0 macOS CI race).
        events = []

        class Conn:
            def settimeout(self, _t):
                pass

            def makefile(self, *_a, **_k):
                outer = self

                class F:
                    def readline(self):
                        return (json.dumps(outer.req) + "\n").encode()

                    def write(self, b):
                        events.append(("line", b.decode().strip()))

                return F()

        a = types.SimpleNamespace(precision="fp8", model_dir="/m", offload="off", sim_vram_gb=0.0,
                                  rebuild_transformer=True, serve="/nonexistent/sock")
        srv = ltx_worker.Server.__new__(ltx_worker.Server)
        srv.a, srv.engine = a, types.SimpleNamespace(run=lambda *_a, **_k: None, drop_transformer=lambda: None)
        srv.write_info = lambda state, message="": events.append(("info", state))
        base = {"precision": "fp8", "model_dir": "/m", "offload": "off", "sim_vram_gb": 0.0,
                "rebuild_transformer": True, "in": "x", "chunks": [[0, 9]], "out_prefix": "o"}
        with mock.patch.object(ltx_worker.colour, "Converter", lambda *_a: None):
            for unload, want_last in ((True, "exiting"), (False, "ready")):
                events.clear()
                conn = Conn()
                conn.req = {**base, "unload": unload}
                self.assertEqual(srv.handle(conn), "unload" if unload else "ok")
                i = events.index(("line", "done"))
                if unload:
                    self.assertIn(("info", "exiting"), events[:i], events)
                self.assertEqual(events[-1], ("info", want_last), events)
            events.clear()
            conn = Conn()
            conn.req = {**base, "precision": "bf16"}  # another precision: restart
            self.assertEqual(srv.handle(conn), "restart")
            self.assertEqual(events, [("info", "exiting"), ("line", "restart")])

    def test_a_server_that_does_not_exit_is_an_error(self):
        import job

        with tempfile.TemporaryDirectory() as root:
            self._resident(root, {"unload": False, "rebuild_transformer": False}, delay="30")
            with mock.patch.object(job, "EXIT_WAIT_S", 1.0), self.assertRaises(RuntimeError) as err:
                self._resident(root, {"unload": True, "rebuild_transformer": True})
            self.assertIn("did not exit", str(err.exception))

    def test_stale_exiting_record_is_ignored(self):
        # PR #4 review: a worker killed during its exit leaves "exiting" in the info file; if its pid is
        # reused, the next job must not wait EXIT_WAIT_S for that pid and fail. A wrong "stale" would start
        # a second server next to an exiting one (it deleted the new server's socket: CI hang, v1.1.0),
        # so only a name that differs from the recorded one, or old age, makes a record stale.
        import job

        now, me = time.time(), os.getpid()
        stale = job.ResidentChannel._stale_exiting
        with mock.patch.object(job.oslayer, "process_name", return_value="sleep"):
            self.assertTrue(stale({"pid": me, "state": "exiting", "time": now, "name": "python3.14"}))
            self.assertFalse(stale({"pid": me, "state": "exiting", "time": now}))  # no name recorded: trust it
        with mock.patch.object(job.oslayer, "process_name", return_value="Python"):  # e.g. a framework Python
            self.assertFalse(stale({"pid": me, "state": "exiting", "time": now, "name": "Python"}))
        with mock.patch.object(job.oslayer, "process_name", return_value=""):  # name unreadable: trust it
            self.assertFalse(stale({"pid": me, "state": "exiting", "time": now, "name": "python3"}))
        self.assertTrue(stale({"pid": me, "state": "exiting", "time": now - job.STALE_EXITING_S - 1}))

    def test_job_starts_past_a_stale_exiting_record(self):
        import job

        with tempfile.TemporaryDirectory() as root:
            run = os.path.join(root, "run")
            os.makedirs(run)
            sleeper = subprocess.Popen(["sleep", "30"])  # the reused pid: alive, not Python
            try:
                with open(os.path.join(run, "worker.sock.json"), "w") as f:
                    json.dump({"pid": sleeper.pid, "state": "exiting", "time": time.time(), "name": "python3"}, f)
                with mock.patch.object(job, "EXIT_WAIT_S", 2.0):
                    _, lines = self._resident(root, {"unload": True, "rebuild_transformer": True})
                self.assertEqual(lines[-1], "done")
            finally:
                sleeper.kill()
                sleeper.wait()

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

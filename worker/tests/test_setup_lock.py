"""Setup's plain message when a locked package changed on its download server (#12)."""

from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "helper"))

import setup_helper  # noqa: E402

# uv's output on 2026-12-26 (issue #12)
UV_TAIL = [
    "error: Failed to download `torchaudio==2.11.1+cu132`",
    "  cause: Hash mismatch for `torchaudio==2.11.1+cu132`",
    "",
    "Expected:",
    "  sha256:f51f8e708924687935c0c24f616464326b6bc659a69ffdbe0e6a2fee00ee39db",
    "",
    "Computed:",
    "  sha256:0fe03185cf2f6e0492c622bcce6222b2492646c8e651f98ff3c1b3e8544b1aee",
]


class FakeProgress:
    def update(self, frac: float, text: str) -> None:
        pass

    def cancelled(self) -> bool:
        return False


class LockMismatchTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.home = os.environ.get("HOME")
        os.environ["HOME"] = self.tmp.name  # the helper logs to ~/.cache: keep it out of the real log

    def tearDown(self) -> None:
        if self.home is not None:
            os.environ["HOME"] = self.home
        self.tmp.cleanup()

    def test_message_names_the_package_and_the_releases_page(self) -> None:
        msg = setup_helper.lock_mismatch_message(UV_TAIL)
        self.assertIn("torchaudio==2.11.1+cu132", msg)
        self.assertIn("Retrying will not help", msg)
        self.assertIn(setup_helper.RELEASES_URL, msg)

    def test_other_failures_keep_the_old_message(self) -> None:
        self.assertEqual(setup_helper.lock_mismatch_message(["error: Failed to fetch", "  cause: timed out"]), "")

    def test_run_does_not_retry_a_hash_mismatch(self) -> None:
        script = os.path.join(self.tmp.name, "fake_uv.py")
        with open(script, "w") as f:
            f.write("import sys\nprint(%r)\nsys.exit(1)\n" % "\n".join(UV_TAIL))
        t0 = time.time()
        with self.assertRaises(setup_helper.LockMismatch) as ctx:
            setup_helper.run([sys.executable, script], dict(os.environ), "runtime: Python packages",
                             FakeProgress(), 0.05, retries=2)
        self.assertLess(time.time() - t0, 8.0)  # a retry would sleep 10 s first
        self.assertIn("torchaudio", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

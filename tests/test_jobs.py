"""Tests for job manager: max_workers serialization (A2) and pruning (A7)."""
import threading
import time
import unittest

from tests.helpers import ROOT  # noqa: F401
from backend import jobs
from backend.config import settings


class TestJobSerialization(unittest.TestCase):
    def setUp(self):
        settings.set("max_workers", 1)
        self.mgr = jobs.JobManager()

    def test_only_one_job_runs_at_a_time(self):
        state = {"cur": 0, "max": 0, "lock": threading.Lock()}

        def make_job():
            def fn(job):
                with state["lock"]:
                    state["cur"] += 1
                    state["max"] = max(state["max"], state["cur"])
                time.sleep(0.3)
                with state["lock"]:
                    state["cur"] -= 1
            return fn

        j1 = self.mgr.submit("test", "a", make_job())
        j2 = self.mgr.submit("test", "b", make_job())
        j1.thread.join(timeout=5)
        j2.thread.join(timeout=5)
        self.assertEqual(state["max"], 1, "max_workers=1 must serialize jobs")
        self.assertEqual(j1.status, "completed")
        self.assertEqual(j2.status, "completed")

    def test_prune_keeps_registry_bounded(self):
        for i in range(60):
            j = self.mgr.submit("test", f"j{i}", lambda job: None)
            j.thread.join(timeout=5)
        # 60 finished jobs, prune keeps at most ~50 + any running.
        self.assertLessEqual(len(self.mgr.list()), 55)


if __name__ == "__main__":
    unittest.main()
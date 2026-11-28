"""Unit tests: hardware detection structure + multi-GPU independence."""
import unittest

from tests.helpers import ROOT  # noqa: F401
from backend import hardware


class TestHardware(unittest.TestCase):
    def setUp(self):
        self.p = hardware.detect_all()

    def test_structure(self):
        for key in ("cpu", "ram", "gpu", "gpu_count", "capabilities",
                    "storage", "runtimes", "platform", "fingerprint"):
            self.assertIn(key, self.p)

    def test_cpu_fields(self):
        cpu = self.p["cpu"]
        self.assertIn("model", cpu)
        self.assertIn("cores", cpu)
        self.assertIn("threads", cpu)
        self.assertGreater(cpu["cores"], 0)

    def test_ram_fields(self):
        ram = self.p["ram"]
        self.assertGreater(ram["total_bytes"], 0)
        self.assertIn("available_bytes", ram)

    def test_gpu_independent(self):
        # Each GPU is a separate dict with its own VRAM limit (never merged).
        for g in self.p["gpu"]:
            self.assertIn("index", g)
            self.assertIn("vram_total_mb", g)
        idxs = [g["index"] for g in self.p["gpu"]]
        self.assertEqual(len(idxs), len(set(idxs)), "GPU indices must be unique")

    def test_fingerprint_stable(self):
        p2 = hardware.detect_all()
        self.assertEqual(self.p["fingerprint"], p2["fingerprint"])

    def test_storage(self):
        s = self.p["storage"]
        self.assertGreater(s["total_bytes"], 0)
        self.assertIn("free_gb", s)


if __name__ == "__main__":
    unittest.main()
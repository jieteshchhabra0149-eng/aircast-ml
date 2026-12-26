"""Regression tests for protected reports; never read actual source data."""
import contextlib
import io
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from aircast import calibration_audit, temporal_audit
from aircast.output import reserve_run_directory


class ProtectedOutputTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def call_cli(self, module, destination, run):
        argv = [module.__name__, "--out", str(destination)]
        with patch("sys.argv", argv), patch.object(module, "run", run), \
                contextlib.redirect_stdout(io.StringIO()):
            module.main()

    def test_existing_reports_rejected_before_archive_processing(self):
        for module in (calibration_audit, temporal_audit):
            with self.subTest(module=module.__name__):
                existing = self.root / "recorded.json"
                original = b"frozen historic metrics\n"
                existing.write_bytes(original)
                def forbidden(*args):
                    self.fail("existing output must be rejected before processing input")
                with self.assertRaisesRegex(FileExistsError, "choose a fresh"):
                    self.call_cli(module, existing, forbidden)
                self.assertEqual(existing.read_bytes(), original)

    def test_existing_audit_directory_and_symlinks_rejected(self):
        target = self.root / "target"
        target.mkdir()
        broken = self.root / "broken.json"
        broken.symlink_to(self.root / "missing")
        linked = self.root / "link.json"
        linked.symlink_to(target)
        for module in (calibration_audit, temporal_audit):
            for path in (target, broken, linked):
                with self.subTest(module=module.__name__, path=path):
                    def forbidden(*args):
                        self.fail("invalid output must be rejected before processing input")
                    with self.assertRaises(FileExistsError):
                        self.call_cli(module, path, forbidden)
        self.assertFalse((self.root / "missing").exists())

    def test_fresh_audit_report_is_written_exactly(self):
        for module in (calibration_audit, temporal_audit):
            path = self.root / module.__name__ / "fresh.json"
            self.call_cli(module, path, lambda *args: {"synthetic": True})
            self.assertEqual(path.read_text(), '{\n  "synthetic": true\n}\n')

    def test_racing_report_is_not_overwritten(self):
        for module in (calibration_audit, temporal_audit):
            with self.subTest(module=module.__name__):
                path = self.root / (module.__name__ + ".json")
                def racing_writer(*args):
                    path.write_text("another run won")
                    return {"synthetic": True}
                with self.assertRaises(FileExistsError):
                    self.call_cli(module, path, racing_writer)
                self.assertEqual(path.read_text(), "another run won")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
    def test_benchmark_entrypoint_rejects_existing_output_before_data_access(self):
        from aircast import benchmark
        from types import SimpleNamespace
        path = self.root / "existing-benchmark"
        path.mkdir()
        args = SimpleNamespace(out=str(path))
        with patch.object(benchmark, "get_archive", side_effect=AssertionError("archive accessed")):
            with self.assertRaises(FileExistsError):
                benchmark.run(args)

    def test_benchmark_directory_reservation_and_existing_data(self):
        out = self.root / "runs" / "benchmark"
        self.assertEqual(reserve_run_directory(out), out)
        result = out / "metrics.csv"
        result.write_bytes(b"old,metrics")
        with self.assertRaises(FileExistsError):
            reserve_run_directory(out)
        self.assertEqual(result.read_bytes(), b"old,metrics")
        for path in (result, self.root / "broken"):
            if path.name == "broken":
                path.symlink_to(self.root / "never-created")
            with self.assertRaises(FileExistsError):
                reserve_run_directory(path)
        self.assertFalse((self.root / "never-created").exists())


if __name__ == "__main__":
    unittest.main()

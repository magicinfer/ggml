"""Offline checks for the two hardware Runtime selection paths."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "script"))
import asic
import runner


class RuntimeSelectionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.system = self.root / "system"
        self.system.mkdir()
        self.fallback = self.root / "runtime/lib"
        self.fallback.mkdir(parents=True)
        self.env, self.expected = asic.board_env({"runtime_lib_dir": self.system}, self.root)
        self.result = {}
        for name in ("libruntime.so", "libinference_api.so"):
            (self.fallback / name).touch()

    def select(self, probe):
        return runner.select_runtime(self.root, self.env, self.expected, self.result, probe)

    def test_system_preferred(self):
        self.assertEqual(self.select(lambda: self.expected["libruntime.so"]), self.system / "libruntime.so")
        self.assertEqual(self.result, {"runtime_source": "system"})
        self.assertNotIn(str(self.fallback), self.env["LD_LIBRARY_PATH"])

    def test_infer_rechecks_both_libraries_and_keeps_host_pcie(self):
        self.expected["libinference_api.so"] = self.system / "libinference_api.so"
        pcie = "libnxc2c-pcie.so.4"

        def probe():
            for name in ("libruntime.so", "libinference_api.so"):
                self.expected[name].stat()
            return runner.check_infer_bindings(self.root / "test", self.root, self.env, self.expected, self.system)

        with patch.object(runner, "check_bindings", return_value={pcie: str(self.system / pcie)}):
            self.assertEqual(self.select(probe), {pcie: self.system / pcie})
        self.assertEqual(self.result["runtime_source"], "payload")
        self.assertEqual(self.env["LD_LIBRARY_PATH"].split(":")[0], str(self.fallback))
        with patch.object(runner, "check_bindings", return_value={pcie: str(self.fallback / pcie)}):
            with self.assertRaisesRegex(runner.RunError, "PCIe"):
                probe()

    def test_board_fallback_still_requires_board_nxmap(self):
        nxmap = "libnxmap.so.1.0"
        (self.system / nxmap).touch()
        (self.root / "lib").mkdir()
        self.expected["libop.so"].touch()
        cases = [{"argv": ["test"]}]

        def probe():
            return asic.check_board_bindings(self.root, cases, self.root, self.env, self.expected, self.system)

        bindings = {nxmap: str(self.system / nxmap), "libinference_api.so": str(self.fallback / "libinference_api.so")}
        with patch.object(runner, "check_elf"), patch.object(runner, "check_bindings", side_effect=[
                runner.RunError("unresolved SDK dependency"), bindings]) as check:
            self.assertEqual(self.select(probe)[nxmap]["path"], str(self.system / nxmap))
            self.assertEqual(check.call_count, 2)
        self.assertIn("unresolved", self.result["runtime_fallback_reason"])
        (self.fallback / nxmap).touch()
        with patch.object(runner, "check_bindings", return_value={nxmap: str(self.fallback / nxmap)}):
            with self.assertRaisesRegex(runner.RunError, "must come from"):
                probe()

    def test_failed_recheck_blocks_execution(self):
        def fail():
            raise runner.RunError("bad binding")

        with self.assertRaisesRegex(runner.RunError, "bad binding"):
            self.select(fail)

    def test_incomplete_payload_blocks_execution(self):
        def fail():
            raise runner.RunError("bad binding")

        (self.fallback / "libinference_api.so").unlink()
        with self.assertRaisesRegex(runner.RunError, "incomplete fallback"):
            self.select(fail)

    def test_no_retry_on_cancellation(self):
        def cancel():
            raise runner.Cancelled("stop")

        with self.assertRaises(runner.Cancelled):
            self.select(cancel)
        self.assertNotIn("runtime_fallback_reason", self.result)

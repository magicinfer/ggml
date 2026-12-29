"""Offline tests for PCIe selection, SSH and Device Runtime preflight."""

import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

CI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CI / "script"))
import infer_card_config as host
import infer_card_discovery as discovery
import infer_device_runtime as device


class InferCardTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.pcie = "/dev/nxc2c_pcie_c1"
        self.refs = self.root / "refcnt"
        self.proc = self.root / "proc"
        self.build = self.root / "build_info.json"
        for module, name, value in [(host, "NNP_REFCNT", self.refs), (device, "PROC", self.proc),
                                    (device, "BUILD_INFO", self.build)]:
            override = patch.object(module, name, value)
            override.start()
            self.addCleanup(override.stop)
        self.password = self.root / "infer-device-password"
        self.password.write_text("test-only-secret")
        self.password.chmod(0o600)
        env = patch.dict(os.environ, GX815P_INFER_DEVICE_PASSWORD_FILE=str(self.password),
                         ALLSPARK_INFER_DEVICE_HOST="192.168.21.100")
        env.start()
        self.addCleanup(env.stop)
        self.report = self.root / "card-config.json"
        self.config = self.root / "board.json"
        self.config.write_text(json.dumps({"profiles": {"default": {"kernelbuffer_size": 128},
                                                       "worker": {"kernelbuffer_size": 256}}}))

    def run_host(self, *options, status=0):
        argv = ["infer_card_config.py", "--report", str(self.report), *options]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(host.main(), status, output.getvalue())
        return output.getvalue().strip()

    def test_single_pcie_device_filters_control_node_and_regular_files(self):
        paths = [Path("/dev/nxc2c_pcie_ctrl"), Path(self.pcie), Path("/dev/nxc2c_pcie_c2")]
        with patch.object(Path, "glob", return_value=paths), \
                patch.object(Path, "is_char_device", side_effect=[True, False]):
            self.assertEqual(discovery.single_pcie_device(), self.pcie)

    def test_no_card_or_multiple_cards_never_selects_first(self):
        for paths in ([], [Path(self.pcie), Path("/dev/nxc2c_pcie_c0")]):
            with self.subTest(paths=paths), patch.object(Path, "glob", return_value=paths), \
                    patch.object(Path, "is_char_device", return_value=True), patch.object(subprocess, "run") as run:
                self.run_host("--validate-only", status=2)
                run.assert_not_called()
                self.assertIn("expected one PCIe card", json.loads(self.report.read_text())["error"])

    def test_assignment_must_match_only_card(self):
        with patch.object(host, "single_pcie_device", return_value=self.pcie), patch.object(subprocess, "run") as run:
            self.run_host("--pcie", "/dev/nxc2c_pcie_c0", status=2)
            run.assert_not_called()

    def test_validate_only_does_not_access_card_or_issue_verified_report(self):
        with patch.object(host, "single_pcie_device", return_value=self.pcie), patch.object(subprocess, "run") as run:
            self.assertEqual(self.run_host("--validate-only"), self.pcie)
            run.assert_not_called()
        self.assertFalse(self.report.exists())

    def test_unsafe_password_file_rejected_before_ssh(self):
        with patch.object(subprocess, "run") as run:
            self.password.chmod(0o644)
            self.run_host("--validate-only", status=2)
            self.assertIn("chmod 600", json.loads(self.report.read_text())["error"])
            run.assert_not_called()

    def test_device_target_override(self):
        with patch.dict(os.environ, ALLSPARK_INFER_DEVICE_HOST="board.local"):
            self.assertEqual(host.device_ssh()[-1], "root@board.local")
        with patch.dict(os.environ, ALLSPARK_INFER_DEVICE_HOST="board -o bad"):
            with self.assertRaises(ValueError):
                host.device_ssh()

    def test_missing_password_file_reports_all_cases_not_run(self):
        # Emulate only the reporting container. No Build, SDK download or device access is allowed.
        docker = self.root / "docker"
        docker.write_text("""#!/usr/bin/env bash
set -eu
[[ "$1" == run ]]
while [[ "$1" != python3 ]]; do shift; done
[[ "$4" == test && " $* " == *" --card-preflight-error "* ]]
exec "$@"
""")
        docker.chmod(0o755)
        for tool in ("npu-smi", "ssh", "sshpass"):
            (self.root / tool).symlink_to("/bin/false")
        missing = self.root / "missing"
        env = {"PATH": str(self.root) + os.pathsep + os.environ["PATH"], "GX815P_INFER_DEVICE_PASSWORD_FILE": str(missing)}
        result = subprocess.run(["bash", str(CI / "run_infer.sh"), "check-host", "--run-dir", str(self.root)],
                                env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2, result.stderr)
        results = self.root / "results"
        report = json.loads((results / "final-result.json").read_text())
        self.assertEqual(report["classification"], "INFRA_FAIL")
        self.assertIn(str(missing), report["error"])
        self.assertTrue(report["cases"])
        self.assertEqual({case["status"] for case in report["cases"]}, {"NOT_RUN"})
        suite = ET.parse(results / "junit.xml").getroot()
        self.assertEqual(suite.get("errors"), "1")
        self.assertEqual(int(suite.get("skipped")), len(report["cases"]))

    def test_busy_card_stops_before_ssh(self):
        with patch.object(host, "single_pcie_device", return_value=self.pcie), \
                patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "busy")) as run:
            self.run_host("--mode", "apply", status=2)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0], ["npu-smi", "info", "-t", "process", "-i", "1", "-c", "0"])
        self.assertIn("busy", json.loads(self.report.read_text())["error"])

    def test_ssh_failure_prevents_verification(self):
        responses = [subprocess.CompletedProcess([], 0, "No running npu_worker process"),
                     subprocess.CompletedProcess([], 255, "", "Permission denied")]
        with patch.object(host, "single_pcie_device", return_value=self.pcie), \
                patch.object(subprocess, "run", side_effect=responses):
            self.run_host("--mode", "check", status=2)
        report = json.loads(self.report.read_text())
        self.assertFalse(report["verified"])
        self.assertIn("Permission denied", report["error"])

    def setup_host_driver(self):
        self.refs.write_text("0\n")
        self.build.write_text(json.dumps({"branch": "release/everest/idk_linux/1.3.0"}))
        boot = self.proc / "sys/kernel/random/boot_id"
        boot.parent.mkdir(parents=True)
        boot.write_text("test-boot\n")
        (self.proc / "1").mkdir()
        (self.proc / "1/comm").write_text("systemd\n")

    def test_host_driver_in_use_or_bad_count_stops_before_ssh(self):
        for value in ("1", "-1", "", "unknown"):
            with self.subTest(value=value), patch.object(host, "single_pcie_device", return_value=self.pcie), \
                    patch.object(subprocess, "run") as run:
                self.refs.write_text(value)
                self.run_host("--mode", "apply", status=2)
                run.assert_not_called()
                self.assertIn("refcnt", json.loads(self.report.read_text())["error"])

    def test_failed_host_query_never_means_idle(self):
        for refs, data in [(False, "No running npu_worker process"), (True, "gateway unavailable")]:
            if refs:
                self.setup_host_driver()
            with self.subTest(refs=refs), patch.object(host, "single_pcie_device", return_value=self.pcie), \
                    patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 1, data)) as run:
                self.run_host("--mode", "apply", status=2)
                self.assertEqual(run.call_count, 1)
                self.assertFalse(json.loads(self.report.read_text())["verified"])

    def run_on_board(self, *options, status=0):
        # Run the Device CLI against a temporary file, never the system configuration.
        def invoke(command, **kwargs):
            if command[0] == "npu-smi":
                if self.refs.exists():
                    self.assertEqual(command[1:], ["info", "-t", "boot-id", "-i", "1", "-c", "0", "--json"])
                    data = {"npu_id": 1, "chip_id": 0, "boot_id": "test-boot"}
                    return subprocess.CompletedProcess(command, 0, json.dumps(data))
                self.assertEqual(command[-4:], ["-i", "1", "-c", "0"])
                return subprocess.CompletedProcess(command, 0, "No running npu_worker process")
            self.assertEqual(command[:4], ["sshpass", "-f", str(self.password), "ssh"])
            self.assertEqual(command[-2], "root@192.168.21.100")
            self.assertNotIn(self.password.read_text(), str(command))
            self.assertEqual(kwargs["input"], Path(device.__file__).read_text())
            argv = shlex.split(command[-1])
            self.assertEqual(argv[:2], ["python3", "-"])
            with patch.object(sys, "argv", argv[1:]), redirect_stdout(io.StringIO()) as output:
                code = device.main()
            return subprocess.CompletedProcess(command, code, output.getvalue(), "")

        with patch.object(device, "CONFIG", self.config), patch.object(subprocess, "run", side_effect=invoke), \
                patch.object(host, "single_pcie_device", return_value=self.pcie):
            self.run_host(*options, status=status)
        self.assertNotIn(self.password.read_text(), self.report.read_text())
        return json.loads(self.report.read_text())

    def test_board_workers_block_check_and_apply_before_config(self):
        self.setup_host_driver()
        original = self.config.read_bytes()
        (self.proc / "42").mkdir()
        for name in ("npu_worker", "infer_service"):
            (self.proc / "42/comm").write_text(name + "\n")
            for mode in ("check", "apply"):
                with self.subTest(mode=mode, name=name):
                    report = self.run_on_board("--mode", mode, status=2)
                    self.assertEqual(report["workers"], [{"name": name, "pid": 42}])
                    self.assertFalse(report["verified"])
                    self.assertIn("busy", report["error"])
        self.assertEqual(self.config.read_bytes(), original)
        self.assertFalse(list(self.root.glob("*.bak-*")))

    def test_wrong_board_or_unreadable_process_blocks_apply(self):
        self.setup_host_driver()
        original = self.config.read_bytes()
        boot = self.proc / "sys/kernel/random/boot_id"
        boot.write_text("different")
        self.assertIn("SSH target", self.run_on_board("--mode", "apply", status=2)["error"])
        boot.write_text("test-boot")
        (self.proc / "42").mkdir()
        self.assertIn("42/comm", self.run_on_board("--mode", "apply", status=2)["error"])
        self.assertEqual(self.config.read_bytes(), original)

    def test_idk13_missing_config_is_explicitly_not_applicable(self):
        self.setup_host_driver()
        self.config.unlink()
        for mode in ("check", "apply"):
            report = self.run_on_board("--mode", mode)
            self.assertEqual(report["process_check"], "nnp_host+proc")
            self.assertEqual(report["workers"], [])
            self.assertTrue(device.runtime_verified(report))
            self.assertFalse(report["updated"])
            self.assertEqual(report["kernel_buffer"], "not_applicable")
            self.assertNotIn("after_mib", report)
            self.assertFalse(self.config.exists())
            self.assertFalse(device.runtime_verified(dict(report, workers=None)))
            self.assertFalse(device.runtime_verified(dict(report, process_check="npu-smi")))
            self.assertFalse(device.runtime_verified(dict(report, boot_id="")))
            self.assertFalse(device.runtime_verified(dict(report, nnp_host_refcnt="1")))
            self.assertFalse(device.runtime_verified(dict(report, idk_branch="unknown")))

    def test_missing_config_requires_positive_idk_identification(self):
        self.config.unlink()
        self.assertFalse(self.run_on_board(status=2)["verified"])
        self.setup_host_driver()
        for branch in ("release/everest/idk_linux/1.2.1", "unknown", 13):
            self.build.write_text(json.dumps({"branch": branch}))
            self.assertFalse(self.run_on_board("--mode", "apply", status=2)["verified"])

    def test_host_driver_still_validates_existing_config(self):
        self.setup_host_driver()
        self.assertEqual(self.run_on_board(status=2)["before_mib"], 128)
        self.assertEqual(self.run_on_board("--mode", "apply")["after_mib"], 256)
        self.config.write_text("broken")
        self.assertFalse(self.run_on_board("--mode", "apply", status=2)["verified"])
        self.assertEqual(self.config.read_text(), "broken")

    def test_check_never_updates_and_respects_profile_selection(self):
        original = self.config.read_bytes()
        report = self.run_on_board("--mode", "check", status=2)
        self.assertEqual(report["before_mib"], 128)
        self.assertFalse(report["verified"])
        self.assertTrue(self.run_on_board("--worker", "worker")["verified"])
        self.assertTrue(self.run_on_board("--profile-env", "worker")["verified"])
        self.assertEqual(self.config.read_bytes(), original)
        self.assertFalse(list(self.root.glob("*.bak-*")))

    def test_dedicated_card_backs_up_and_updates_once(self):
        original = self.config.read_bytes()
        report = self.run_on_board("--mode", "apply")
        self.assertEqual(report["transport"], "ssh")
        self.assertEqual(report["process_check"], "npu-smi")
        self.assertEqual(report["changed_profiles"], ["default"])
        self.assertEqual(Path(report["backup"]).read_bytes(), original)
        self.assertTrue(report["updated"])
        self.assertFalse(self.run_on_board("--mode", "apply")["updated"])


if __name__ == "__main__":
    unittest.main()

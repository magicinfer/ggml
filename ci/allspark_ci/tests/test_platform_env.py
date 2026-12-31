"""Check the environment inherited by applications using the installed SDK."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "script"
sys.path.insert(0, str(SCRIPT))
import asic
import runner


PLATFORM = SCRIPT / "allspark_platform.source"
BUFFER = "SET_CCA_KERNELBUFFER_SIZE"
LOG_LEVEL = "RUNTIME_LOG_LEVEL"


class PlatformEnvironmentTest(unittest.TestCase):
    def test_defaults_at_source_time(self):
        with tempfile.TemporaryDirectory() as directory:
            for platform in ("x86_sim", "x86_infer", "aarch64"):
                install_env = {"PATH": os.environ["PATH"], "ALLSPARK_DEPENDENCY_ROOT": directory,
                               BUFFER: "1073741824", LOG_LEVEL: "3"}
                subprocess.run([
                    "bash", "-ec",
                    'source "$1"; write_allspark_env_source "$2" GX815P runtime aclib sim_v21_2',
                    "bash", PLATFORM, platform,
                ], cwd=directory, env=install_env, stdout=subprocess.DEVNULL, check=True)
                for value, level in ((None, None), ("", ""), ("536870912", "1")):
                    with self.subTest(platform=platform, value=value, level=level):
                        env = {"PATH": os.environ["PATH"]}
                        if value is not None:
                            env[BUFFER] = value
                        if level is not None:
                            env[LOG_LEVEL] = level
                        actual = subprocess.check_output([
                            "bash", "-ec", 'source ./allspark_env.source; env',
                        ], cwd=directory, env=env, text=True)
                        exported = dict(line.split("=", 1) for line in actual.splitlines())
                        expected = (value or "268435456") if platform == "x86_sim" else value
                        self.assertEqual(exported.get(BUFFER), expected)
                        self.assertEqual(exported.get(LOG_LEVEL), level or "0")

    def test_runtime_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for value in (None, "", "536870912"):
                overrides = {} if value is None else {BUFFER: value}
                with self.subTest(value=value), patch.dict(os.environ, overrides, clear=True):
                    for target in ("sim", "infer"):
                        args = SimpleNamespace(target=target, idk=root)
                        env, _ = runner.runtime_environment(args, root)
                        expected = (value or "268435456") if target == "sim" else None
                        self.assertEqual(env.get(BUFFER), expected, target)
                    env, _ = asic.board_env({"runtime_lib_dir": root}, root)
                    self.assertNotIn(BUFFER, env)


if __name__ == "__main__":
    unittest.main()

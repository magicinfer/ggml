"""Check the environment inherited by applications using the installed SDK."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path


PLATFORM = Path(__file__).resolve().parents[1] / "script/allspark_platform.source"
BUFFER = "SET_CCA_KERNELBUFFER_SIZE"


class PlatformEnvironmentTest(unittest.TestCase):
    def test_kernel_buffer_at_source_time(self):
        with tempfile.TemporaryDirectory() as directory:
            for platform in ("x86_sim", "x86_infer", "aarch64"):
                install_env = {"PATH": os.environ["PATH"], "ALLSPARK_DEPENDENCY_ROOT": directory,
                               BUFFER: "1073741824"}
                subprocess.run([
                    "bash", "-ec",
                    'source "$1"; write_allspark_env_source "$2" GX815P runtime aclib sim_v21_2',
                    "bash", PLATFORM, platform,
                ], cwd=directory, env=install_env, stdout=subprocess.DEVNULL, check=True)
                for value in (None, "", "536870912"):
                    with self.subTest(platform=platform, value=value):
                        env = {"PATH": os.environ["PATH"]}
                        if value is not None:
                            env[BUFFER] = value
                        actual = subprocess.check_output([
                            "bash", "-ec", 'source ./allspark_env.source; env',
                        ], cwd=directory, env=env, text=True)
                        exported = dict(line.split("=", 1) for line in actual.splitlines())
                        expected = (value or "268435456") if platform == "x86_sim" else value
                        self.assertEqual(exported.get(BUFFER), expected)


if __name__ == "__main__":
    unittest.main()

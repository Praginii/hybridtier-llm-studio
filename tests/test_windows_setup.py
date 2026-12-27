"""Exercise only the setup status block, without installing or launching anything."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(os.name == "nt", "requires Windows cmd.exe")
class WindowsSetupTests(unittest.TestCase):
    def test_engine_checks(self):
        setup = (Path(__file__).resolve().parents[1] / "Setup_HybridTier.bat").read_text(encoding="utf-8")
        block = setup[setup.index("rem 4."):setup.index("rem 5.")]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            script = root / "check.bat"
            script.write_text("@echo off\n" + block + "\necho Finished\n", encoding="utf-8")
            for installed in (False, True):
                if installed:
                    for name in ("llama_cpp/llama-server.exe", "colibri/qwen36.exe"):
                        stub = root / "engines" / name
                        stub.parent.mkdir(parents=True)
                        stub.touch()
                result = subprocess.run(
                    ["cmd.exe", "/d", "/c", "check.bat"], cwd=root,
                    capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("Finished", result.stdout)
                self.assertEqual(result.stdout.count("integrated" if installed else "not yet downloaded"), 2)

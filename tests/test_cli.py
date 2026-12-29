import tempfile
import unittest
from pathlib import Path

from run import parse_options


class CliTest(unittest.TestCase):
    def test_scheduling_defaults_and_overrides(self):
        defaults, _ = parse_options([])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            args = ["--config", str(path)]
            for key in ("zos", "adaptive_prefill"):
                with self.subTest(key=key):
                    flag = key.replace("_", "-")
                    self.assertTrue(defaults[key])
                    path.write_text("model: Qwen3-0.6B\n")
                    self.assertTrue(parse_options(args)[0][key])
                    path.write_text(f"{key}: false\n")
                    self.assertFalse(parse_options(args)[0][key])
                    self.assertTrue(parse_options([*args, f"--{flag}"])[0][key])
                    path.write_text(f"{key}: true\n")
                    self.assertTrue(parse_options(args)[0][key])
                    self.assertFalse(parse_options([*args, f"--no-{flag}"])[0][key])

import tempfile
import unittest
from pathlib import Path

from run import parse_options


class CliTest(unittest.TestCase):
    def test_zos_defaults_and_overrides(self):
        self.assertTrue(parse_options([])[0]["zos"])
        self.assertFalse(parse_options(["--no-zos"])[0]["zos"])

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            args = ["--config", str(path)]
            path.write_text("model: Qwen3-0.6B\n")
            self.assertTrue(parse_options(args)[0]["zos"])
            path.write_text("zos: false\n")
            self.assertFalse(parse_options(args)[0]["zos"])
            self.assertTrue(parse_options([*args, "--zos"])[0]["zos"])

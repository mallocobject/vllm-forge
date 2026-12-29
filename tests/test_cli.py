import tempfile
import unittest
from pathlib import Path

from run import parse_options


class CliTest(unittest.TestCase):
    def test_single_gpu_default_and_shared_cache_overrides(self):
        defaults, _ = parse_options([])
        self.assertEqual(defaults["dp_size"], 1)
        self.assertEqual(defaults["host_kv_blocks"], 0)
        self.assertEqual(defaults["disk_kv_blocks"], 0)
        cfg, batch = parse_options(
            [
                "--dp-size",
                "2",
                "--batch",
                "--host-kv-blocks",
                "8",
                "--host-cache-dir",
                "/dev/shm/example",
                "--disk-kv-blocks",
                "48",
                "--disk-cache-dir",
                "/tmp/example",
                "--cache-namespace",
                "example",
            ]
        )
        self.assertTrue(batch)
        self.assertEqual(
            (cfg["dp_size"], cfg["host_kv_blocks"], cfg["disk_kv_blocks"]), (2, 8, 48)
        )
        self.assertEqual(cfg["host_cache_dir"], "/dev/shm/example")
        self.assertEqual(cfg["disk_cache_dir"], "/tmp/example")
        self.assertEqual(cfg["cache_namespace"], "example")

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

"""Optional real vLLM CLI smoke test. Does not load a model."""

import importlib.util
import subprocess
import sys
import unittest


@unittest.skipUnless(importlib.util.find_spec("vllm"), "requires vLLM 0.30.0")
class ServeTests(unittest.TestCase):
    def test_plugin_discovery(self):
        output = subprocess.check_output(
            [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", "--help=all"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=180,
        )
        for option in ("--mbt-policy", "--mbt-cap", "--mbt-large-threshold"):
            self.assertIn(option, output)

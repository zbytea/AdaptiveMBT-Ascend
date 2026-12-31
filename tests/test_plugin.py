"""Test the installed entry point against a small vLLM interface double."""

import argparse
import importlib
import logging
import pickle
import sys
import unittest
from importlib.metadata import entry_points
from types import SimpleNamespace as NS
from unittest.mock import patch


class EngineArgs:
    @staticmethod
    def add_cli_args(parser):
        parser.add_argument("--scheduler-cls")
        return parser

    @classmethod
    def from_cli_args(cls, args):
        engine = cls()
        engine.scheduler_cls = args.scheduler_cls
        return engine

    def create_engine_config(
        self, *, limit=None, asynchronous=False, extra=None, chunk=True
    ):
        return NS(
            scheduler_config=NS(
                async_scheduling=asynchronous,
                enable_chunked_prefill=chunk,
                scheduler_cls=self.scheduler_cls,
                max_num_batched_tokens=8192,
                max_num_scheduled_tokens=limit,
            ),
            additional_config=extra or {},
        )


class AsyncEngineArgs(EngineArgs):
    pass


class Native:
    def __init__(self, config):
        self.scheduler_config = config.scheduler_config
        self.need_mamba_block_aligned_split = False
        self.max_num_scheduled_tokens = (
            self.scheduler_config.max_num_scheduled_tokens
            or self.scheduler_config.max_num_batched_tokens
        )
        self.running = [NS(num_prompt_tokens=10, num_computed_tokens=10)]
        self.waiting = [NS(num_prompt_tokens=10, num_computed_tokens=1)] * 2
        self.skipped_waiting = []

    def schedule(self, throttle_prefills=False):
        return NS(
            total_num_scheduled_tokens=self.max_num_scheduled_tokens,
            throttle=throttle_prefills,
        )


class NativeAsync(Native):
    pass


class PluginTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        modules = {
            "vllm.engine.arg_utils": NS(EngineArgs=EngineArgs),
            "vllm.logger": NS(init_logger=logging.getLogger),
            "vllm.v1.core.sched.async_scheduler": NS(AsyncScheduler=NativeAsync),
            "vllm.v1.core.sched.scheduler": NS(Scheduler=Native),
        }
        mocks = patch.dict(sys.modules, modules)
        mocks.start()
        cls.addClassCleanup(mocks.stop)
        (entry,) = entry_points(group="vllm.general_plugins", name="adaptive_mbt")
        entry.load()()
        entry.load()()  # no duplicate flags or wrappers

    def parse(self, *argv):
        parser = EngineArgs.add_cli_args(argparse.ArgumentParser())
        engine = AsyncEngineArgs.from_cli_args(parser.parse_args(argv))
        self.assertIsInstance(engine, AsyncEngineArgs)
        return engine

    def test_inactive(self):
        for flags in ([], ["--mbt-policy", "none"]):
            config = self.parse(
                *flags, "--scheduler-cls", "other.Original"
            ).create_engine_config()
            self.assertEqual(config.scheduler_config.scheduler_cls, "other.Original")
            self.assertFalse(hasattr(config.scheduler_config, "_adaptive_mbt"))
            self.assertIsNone(
                self.parse(*flags).create_engine_config().scheduler_config.scheduler_cls
            )

    def test_active(self):
        for asynchronous in (False, True):
            for name in ("ppas", "ppas+"):
                cfg = self.parse(
                    "--mbt-policy", name, "--mbt-cap", "768", "--mbt-large-threshold", "123"
                ).create_engine_config(asynchronous=asynchronous, limit=2048)
                cfg = pickle.loads(pickle.dumps(cfg))
                path, cls = cfg.scheduler_config.scheduler_cls.rsplit(".", 1)
                with self.assertLogs("vllm.adaptive_mbt", level="INFO") as logs:
                    scheduler = getattr(importlib.import_module(path), cls)(cfg)
                self.assertIn(f"policy={name}", logs.output[0])
                self.assertEqual(scheduler._mbt_policy.large_threshold, 123)
                self.assertEqual(isinstance(scheduler, NativeAsync), asynchronous)
                with self.assertLogs("vllm.adaptive_mbt", level="INFO") as events:
                    result = scheduler.schedule(throttle_prefills=True)
                    scheduler.schedule()
                self.assertEqual(len(events.output), 1)
                self.assertIn("first pressure step", events.output[0])
                self.assertTrue(result.throttle)
                self.assertEqual(result.total_num_scheduled_tokens, 768)
                self.assertEqual(scheduler.max_num_scheduled_tokens, 2048)
                self.assertEqual(cfg.scheduler_config.max_num_batched_tokens, 8192)
                scheduler.waiting.clear()
                self.assertEqual(scheduler.schedule().total_num_scheduled_tokens, 2048)

    def test_exception_restores_limit(self):
        cfg = self.parse("--mbt-policy=ppas").create_engine_config()
        cls = importlib.import_module("adaptive_mbt.scheduler").PPASScheduler
        scheduler = cls(cfg)
        with (
            patch.object(Native, "schedule", side_effect=RuntimeError("upstream")),
            self.assertRaisesRegex(RuntimeError, "upstream"),
        ):
            scheduler.schedule()
        self.assertEqual(scheduler.max_num_scheduled_tokens, 8192)

    def test_defaults(self):
        engine = self.parse("--mbt-policy", "ppas")
        for limit, expected in ((None, 2048), (2048, 1024)):
            cfg = engine.create_engine_config(limit=limit)
            self.assertEqual(cfg.scheduler_config._adaptive_mbt.cap, expected)
        self.assertIsNone(
            self.parse().create_engine_config().scheduler_config.scheduler_cls
        )

    def test_reject_invalid_and_conflicting_options(self):
        for flags, kwargs in [
            (["--scheduler-cls", "other.Custom"], {}),
            (["--mbt-cap", "2048"], {"limit": 2048}),
            ([], {"chunk": False}),
            ([], {"extra": {"scheduler_config": {"enable_balance_scheduling": True}}}),
            ([], {"extra": {"short_request_first_config": {"enabled": True}}}),
        ]:
            with self.assertRaises(ValueError):
                self.parse("--mbt-policy", "ppas", *flags).create_engine_config(**kwargs)
        for flags in (["--mbt-policy", "typo"], ["--mbt-cap", "0"]):
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                self.parse(*flags)

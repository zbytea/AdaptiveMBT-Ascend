"""Register CLI options before vLLM 0.30.0 builds the serve parser."""

import argparse
from functools import wraps

from .policy import Policy


def _positive(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _add_options(parser):
    group = parser.add_argument_group("AdaptiveMBT")
    group.add_argument(
        "--mbt-policy",
        choices=("none", "ppas", "ppas+"),
        default="none",
        help="Per-step token budget. none keeps the native scheduler.",
    )
    group.add_argument(
        "--mbt-cap",
        type=_positive,
        default=None,
        help="Pressure budget in tokens. Default: min(2048, half the native limit).",
    )
    group.add_argument(
        "--mbt-large-threshold",
        type=_positive,
        default=32768,
        help="P-PAS+ threshold for one running prefill (remaining prompt tokens).",
    )


def _configure(config, options):
    name, cap, large_threshold = options
    sc = config.scheduler_config
    if sc.scheduler_cls is not None:
        raise ValueError(
            f"--mbt-policy {name} conflicts with scheduler {sc.scheduler_cls}. "
            "Disable --scheduler-cls or other Ascend scheduler extensions."
        )
    extra = config.additional_config or {}
    extensions = extra.get("scheduler_config") or {}
    for key in ("enable_balance_scheduling", "short_request_first_config"):
        setting = extensions.get(key, extra.get(key))
        if isinstance(setting, dict):
            setting = setting.get("enabled", False)
        if setting:
            raise ValueError(f"--mbt-policy {name} conflicts with {key}")
    if not sc.enable_chunked_prefill:
        raise ValueError("--mbt-policy requires chunked prefill")

    limit = sc.max_num_scheduled_tokens
    if limit is None:
        limit = sc.max_num_batched_tokens
    if cap is None:
        cap = min(2048, limit // 2)
    if not (0 < cap < limit <= sc.max_num_batched_tokens):
        raise ValueError(
            f"Expected 0 < --mbt-cap ({cap}) < scheduling limit ({limit}) "
            f"<= --max-num-batched-tokens ({sc.max_num_batched_tokens})"
        )
    # v0.30.0 pickles SchedulerConfig for EngineCore. Keep policy per engine,
    # outside Ascend's strictly validated additional_config and graph hash.
    sc._adaptive_mbt = Policy(name, cap, large_threshold)
    cls = "PPASAsyncScheduler" if sc.async_scheduling else "PPASScheduler"
    sc.scheduler_cls = f"adaptive_mbt.scheduler.{cls}"


def register():
    """Idempotent in the CLI, spawned EngineCore and worker processes."""
    from vllm.engine.arg_utils import EngineArgs

    if getattr(EngineArgs, "_adaptive_mbt_registered", False):
        return

    add_cli_args = EngineArgs.add_cli_args
    from_cli_args = EngineArgs.from_cli_args.__func__
    create_engine_config = EngineArgs.create_engine_config

    @wraps(add_cli_args)
    def add(parser, *args, **kwargs):
        parser = add_cli_args(parser, *args, **kwargs)
        _add_options(parser)
        return parser

    @wraps(from_cli_args)
    def parse(cls, args):
        engine = from_cli_args(cls, args)
        name = getattr(args, "mbt_policy", "none")
        if name != "none":
            engine._adaptive_mbt_options = (name, args.mbt_cap, args.mbt_large_threshold)
        return engine

    @wraps(create_engine_config)
    def create(self, *args, **kwargs):
        config = create_engine_config(self, *args, **kwargs)
        options = getattr(self, "_adaptive_mbt_options", None)
        if options is not None:
            # Wait for the platform to resolve async mode and scheduler overrides.
            _configure(config, options)
        return config

    # The general plugin entry point receives no parser in this vLLM version.
    # Adapt only the argument pipeline. No global Scheduler.schedule replacement.
    EngineArgs.add_cli_args = staticmethod(add)
    EngineArgs.from_cli_args = classmethod(parse)
    EngineArgs.create_engine_config = create
    EngineArgs._adaptive_mbt_registered = True

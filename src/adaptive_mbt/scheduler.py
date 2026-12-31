"""Synchronous and asynchronous vLLM 0.30.0 scheduler adapters."""

from vllm.logger import init_logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

logger = init_logger("vllm.adaptive_mbt")


class _BudgetMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        policy = getattr(self.scheduler_config, "_adaptive_mbt", None)
        if policy is None:
            raise RuntimeError("Missing AdaptiveMBT config. Start with --mbt-policy.")
        if not self.scheduler_config.enable_chunked_prefill:
            raise ValueError("AdaptiveMBT requires chunked prefill in EngineCore")
        self._mbt_policy = policy
        self._mbt_last = None
        self._mbt_triggered = False
        logger.info(
            "AdaptiveMBT active policy=%s scheduler=%s max=%d cap=%d "
            "large_threshold=%s mamba_align=%s",
            policy.name,
            type(self).__name__,
            self.max_num_scheduled_tokens,
            policy.cap,
            policy.large_threshold if policy.name == "ppas+" else "off",
            self.need_mamba_block_aligned_split,
        )

    def schedule(self, throttle_prefills: bool = False):
        original = self.max_num_scheduled_tokens
        policy = self._mbt_policy
        pressure = policy.under_pressure(self.running, self.waiting, self.skipped_waiting)
        budget = min(original, policy.cap) if pressure else original
        # Only the EngineCore-owned scheduler instance sees this step's limit.
        # Native Mamba alignment and allocation checks see the same effective MST.
        # Neither SchedulerConfig nor the worker's input capacity is changed.
        self.max_num_scheduled_tokens = budget
        try:
            output = super().schedule(throttle_prefills=throttle_prefills)
        finally:
            self.max_num_scheduled_tokens = original
        if pressure and not self._mbt_triggered:
            logger.info(
                "AdaptiveMBT first pressure step policy=%s budget=%d scheduled=%d",
                policy.name,
                budget,
                output.total_num_scheduled_tokens,
            )
            self._mbt_triggered = True
        if self._mbt_last != budget:
            logger.debug(
                "AdaptiveMBT policy=%s pressure=%s budget=%d scheduled=%d",
                policy.name,
                pressure,
                budget,
                output.total_num_scheduled_tokens,
            )
            self._mbt_last = budget
        return output


class PPASScheduler(_BudgetMixin, Scheduler):
    """Synchronous scheduler."""


class PPASAsyncScheduler(_BudgetMixin, AsyncScheduler):
    """Preserve async placeholder and output tracking."""

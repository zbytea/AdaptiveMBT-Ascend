"""Pure CPU decisions for P-PAS and P-PAS+ (arXiv:2608.15171v2)."""

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import chain
from typing import Protocol


class Request(Protocol):
    num_prompt_tokens: int
    num_computed_tokens: int


@dataclass(frozen=True)
class Policy:
    name: str
    cap: int
    large_threshold: int = 32768

    def __post_init__(self):
        if self.name not in ("ppas", "ppas+"):
            raise ValueError(f"Unknown MBT policy: {self.name}")
        if self.cap < 1 or self.large_threshold < 1:
            raise ValueError("MBT cap and large threshold must be positive")

    def under_pressure(
        self,
        running: Iterable[Request],
        waiting: Iterable[Request],
        skipped: Iterable[Request],
    ) -> bool:
        prefills = decodes = remaining = 0
        for req in running:
            left = req.num_prompt_tokens - req.num_computed_tokens
            if left > 0:
                prefills += 1
                remaining = left  # Only read when exactly one prefill is running.
            else:
                decodes += 1
            if decodes and prefills >= 2:
                return True

        if not decodes:
            return False
        if (
            self.name == "ppas+"
            and prefills == 1
            and decodes >= 2
            and remaining >= self.large_threshold
        ):
            return True

        # Count only unfinished prompts. Stop at the threshold even under overload.
        for req in chain(waiting, skipped):
            if req.num_computed_tokens < req.num_prompt_tokens:
                prefills += 1
                if prefills >= 2:
                    return True
        return False

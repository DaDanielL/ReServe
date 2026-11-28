"""Precision-controller interfaces for admission and reference engines."""

from dataclasses import dataclass
from enum import Enum
from typing import Protocol


class PrecisionMode(str, Enum):
    HIGH = "high"
    LOW = "low"


def profile_name(level: int, count: int) -> str:
    """Name the calibration profile for an ordered set of reduced-precision layers."""
    if level == 0:
        return "high"
    return "low" if level == count else f"mixed-{level}"


class PrecisionController(Protocol):
    async def request_mode(self, mode: PrecisionMode) -> None:
        """Coordinate real weight changes with engine work and KV ownership."""
        ...

    def memory_state(self) -> dict:
        """Report active/reclaimable KV bytes and any outstanding restore transfers."""
        ...


@dataclass(frozen=True)
class RestoreStep:
    """Read-only allocator view of the *next* replacement in the committed layer order.

    All quantities are whole KV blocks. The two capacities already exclude persistent
    workspace and headroom. Peak extra backing includes the destination, coexistence
    and transient staging above the current resident allocation, counted once.
    Unreclaimable empty pages are separate from live KV: they still have GPU readers
    or otherwise cannot be detached. The optional trigger is a controller-supplied
    soft limit on live demand. This snapshot never authorizes a weight copy.
    """

    target: str
    current_capacity_blocks: int
    next_capacity_blocks: int
    peak_extra_blocks: int
    unreclaimable_empty_blocks: int = 0
    trigger_blocks: int | None = None

    def __post_init__(self):
        if not isinstance(self.target, str) or not self.target.strip():
            raise ValueError("identify the next layer or atomic group to restore")
        for value in (
            self.current_capacity_blocks,
            self.next_capacity_blocks,
            self.peak_extra_blocks,
            self.unreclaimable_empty_blocks,
        ):
            if type(value) is not int or value < 0:
                raise ValueError("restore budgets require nonnegative whole blocks")
        if self.next_capacity_blocks > self.current_capacity_blocks:
            raise ValueError("restoring larger weights cannot increase KV capacity")
        if self.trigger_blocks is not None and (
            type(self.trigger_blocks) is not int
            or not 0 <= self.trigger_blocks <= self.next_capacity_blocks
        ):
            raise ValueError("restore trigger must fit the target configuration")

    @property
    def physical_live_limit_blocks(self) -> int:
        physical = min(
            self.next_capacity_blocks, self.current_capacity_blocks - self.peak_extra_blocks
        )
        return physical - self.unreclaimable_empty_blocks

    @property
    def live_limit_blocks(self) -> int:
        physical = self.physical_live_limit_blocks
        return physical if self.trigger_blocks is None else min(physical, self.trigger_blocks)

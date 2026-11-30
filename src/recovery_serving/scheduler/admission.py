"""Client queue priorities and causal, iteration-level admission policies."""

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import ceil

from ..precision import PrecisionMode, RestoreStep
from ..workload import Request

_POLICY_ALIASES = {
    "cost": "time-based",
    "recovery": "space-based",
    "first-come-first-served": "fcfs",
    "first-come-first-serve": "fcfs",
}
DEADLINE_POLICIES = {"time-based", "drain", "space-based"}
SCHEDULER_POLICIES = ("fcfs", "length-based", "time-based", "drain", "space-based")
ADMISSION_POLICIES = {"fifo", *SCHEDULER_POLICIES}


def canonical_policy(name: str) -> str:
    """Resolve a policy identifier from a command, configuration, or saved run."""
    return _POLICY_ALIASES.get(name, name)


def priority(request: Request, policy: str) -> float:
    if policy == "fifo":
        return request.arrival_s
    if policy == "edf":
        return request.deadline_s
    raise ValueError(f"Unknown policy: {policy}")


def blocks(tokens: int, block_tokens: int) -> int:
    return (tokens + block_tokens - 1) // block_tokens


@dataclass(frozen=True)
class OnlineRequest:
    """Only information available at this iteration boundary, in trace-relative seconds."""

    request_id: str
    arrival_s: float
    deadline_s: float
    input_tokens: int
    generated: int = 0
    live_blocks: int = 0


class LengthPredictor:
    """Empirical output distribution conditioned on prompt size and tokens survived."""

    def __init__(self, calibration: Iterable[tuple[int, int]], quantile: float = 0.8):
        if not 0 < quantile <= 1:
            raise ValueError("length quantile must be in (0, 1]")
        buckets = defaultdict(list)
        totals = []
        for prompt, output in calibration:
            if prompt < 1 or output < 1:
                raise ValueError("calibration lengths must be positive")
            buckets[prompt.bit_length()].append(output)
            totals.append(output)
        if not totals:
            raise ValueError("length prediction requires a nonempty calibration split")
        self.buckets = {size: sorted(values) for size, values in buckets.items()}
        self.totals = sorted(totals)
        self.quantile = quantile

    def _survivors(self, request: OnlineRequest) -> tuple[list[int], int]:
        samples = self.buckets.get(request.input_tokens.bit_length(), self.totals)
        start = bisect_right(samples, request.generated)
        if start == len(samples):
            samples = self.totals
            start = bisect_right(samples, request.generated)
        return samples, start

    def remaining(self, request: OnlineRequest) -> int:
        samples, start = self._survivors(request)
        if start == len(samples):
            # Outside calibration support, retain a conservative positive tail.
            return self.totals[ceil(self.quantile * len(self.totals)) - 1]
        rank = start + ceil(self.quantile * (len(samples) - start)) - 1
        return samples[rank] - request.generated

    def projected_blocks(
        self,
        request: OnlineRequest,
        horizon: int,
        block_tokens: int,
        max_new_tokens: int | None = None,
        cache_lag_tokens: int = 0,
    ) -> float:
        end = request.generated + horizon
        if max_new_tokens is not None and end >= max_new_tokens:
            return 0.0
        samples, start = self._survivors(request)
        if start == len(samples):
            # No empirical evidence that this unusually long request will finish soon.
            survival = 1.0
        else:
            survival = (len(samples) - bisect_right(samples, end)) / (len(samples) - start)
        cached = request.input_tokens + max(0, end - cache_lag_tokens)
        live_if_running = max(request.live_blocks, blocks(cached, block_tokens))
        return survival * live_if_running


@dataclass(frozen=True)
class AdmissionState:
    """Budgets available to NEW requests after protecting the running batch's next step.

    reserve_blocks is the remaining public growth allowance. high_target_blocks is
    the legacy single-group target. next_restore describes the next committed layer.
    hold_low_precision releases the soft restore reservation for a burst or a batch
    assigned to reduced precision. admissions_frozen covers any boundary at which the controller cannot admit work.
    """

    now_s: float
    mode: PrecisionMode
    recovery_pressure: bool
    slots: int
    prefill_tokens: int
    available_blocks: int
    reserve_blocks: int
    high_target_blocks: int
    block_tokens: int
    max_new_tokens: int
    deferral_s: float = 0.0
    next_restore: RestoreStep | None = None
    admissions_frozen: bool = False
    hold_low_precision: bool = False
    cache_lag_tokens: int = 0
    request_output_caps: Mapping[str, int] | None = None

    def output_cap(self, request: OnlineRequest) -> int:
        if self.request_output_caps is None:
            return self.max_new_tokens
        return self.request_output_caps[request.request_id]


@dataclass(frozen=True)
class MemoryBlocked:
    request_id: str
    wait_s: float
    required_blocks: int
    available_blocks: int


@dataclass
class AdmissionDecision:
    admitted: list[str]
    forecast_deferred: list[str]
    memory_blocked: MemoryBlocked | None = None
    forecast_step: int | None = None
    restore_limit_blocks: int | None = None
    projected_running_blocks: float | None = None


class RecoveryAwareScheduler:
    def __init__(self, predictor: LengthPredictor, lookahead: int, max_wait_s: float):
        if lookahead < 1 or max_wait_s <= 0:
            raise ValueError("lookahead and aging threshold must be positive")
        self.predictor = predictor
        self.lookahead = lookahead
        self.max_wait_s = max_wait_s

    def schedule(
        self,
        waiting: Sequence[OnlineRequest],
        running: Sequence[OnlineRequest],
        state: AdmissionState,
        service_seconds: Callable[[OnlineRequest, int], float],
        policy: str = "space-based",
    ) -> list[str]:
        """Compatibility API for callers that only need request IDs."""
        return self.plan(waiting, running, state, service_seconds, policy).admitted

    def plan(
        self,
        waiting: Sequence[OnlineRequest],
        running: Sequence[OnlineRequest],
        state: AdmissionState,
        service_seconds: Callable[[OnlineRequest, int], float],
        policy: str = "space-based",
    ) -> AdmissionDecision:
        """Decide admission at one boundary; the controller owns transfers and hard budgets."""
        policy = canonical_policy(policy)
        if policy not in ADMISSION_POLICIES:
            raise ValueError(f"Unknown admission policy: {policy}")
        decision = AdmissionDecision([], [])
        if state.admissions_frozen or state.slots <= 0 or not waiting:
            return decision

        if state.max_new_tokens < 1:
            raise ValueError("the public generation cap must be positive")

        def projected_blocks(request: OnlineRequest, steps: int) -> float:
            return self.predictor.projected_blocks(
                request,
                steps,
                state.block_tokens,
                state.output_cap(request),
                state.cache_lag_tokens,
            )

        def rank(req: OnlineRequest) -> tuple:
            if policy == "fcfs":
                # Stable sorting preserves the queue's arrival order for equal timestamps.
                return (req.arrival_s,)
            if policy == "length-based":
                return (min(state.output_cap(req), self.predictor.remaining(req)), req.arrival_s)
            if policy == "fifo":
                return (0, req.arrival_s, req.request_id)
            if state.now_s - req.arrival_s >= self.max_wait_s:
                return (0, req.arrival_s, req.request_id)  # Oldest protected request first.
            remaining = min(state.output_cap(req), self.predictor.remaining(req))
            slack = req.deadline_s - state.now_s - service_seconds(req, remaining)
            return (1, slack, req.arrival_s, req.request_id)

        recovering = state.recovery_pressure and state.mode == PrecisionMode.LOW
        projected = 0.0
        if (
            policy == "space-based"
            and state.mode == PrecisionMode.LOW
            and not state.hold_low_precision
        ):
            if state.next_restore is not None:
                # A reduced configuration already has a next restore target during the burst.
                # Protect the earliest predicted boundary at which running work alone fits.
                limit = state.next_restore.live_limit_blocks
                decision.restore_limit_blocks = limit
                if limit >= 0:
                    for step in range(1, min(self.lookahead, state.max_new_tokens) + 1):
                        projected = sum(projected_blocks(r, step) for r in running)
                        if projected <= limit:
                            break
                    decision.forecast_step = step
            elif recovering:
                # Old integrations supply only a two-mode target and a fixed horizon.
                decision.restore_limit_blocks = state.high_target_blocks
                decision.forecast_step = self.lookahead
                projected = sum(projected_blocks(r, self.lookahead) for r in running)
        forecast_budget = decision.restore_limit_blocks
        if decision.forecast_step is not None:
            decision.projected_running_blocks = projected
            if state.next_restore is not None:
                # If running work misses the entire window, admit only zero marginal load.
                forecast_budget = max(forecast_budget, projected)
        free, reserve, tokens = state.available_blocks, state.reserve_blocks, state.prefill_tokens
        selected = decision.admitted
        for key, req in sorted(((rank(r), r) for r in waiting), key=lambda pair: pair[0]):
            initial = blocks(req.input_tokens + 1 - state.cache_lag_tokens, state.block_tokens)
            bound = blocks(req.input_tokens + state.output_cap(req), state.block_tokens)
            if req.input_tokens > tokens or initial > free or bound > reserve:
                # Report an actually memory-blocked prefill separately from a voluntary deferral.
                if req.input_tokens <= tokens and bound <= reserve and initial > free:
                    wait = state.now_s - req.arrival_s
                    previous = decision.memory_blocked
                    if previous is None or (-wait, req.request_id) < (
                        -previous.wait_s,
                        previous.request_id,
                    ):
                        decision.memory_blocked = MemoryBlocked(req.request_id, wait, initial, free)
                if policy == "fcfs" or (
                    policy in DEADLINE_POLICIES and key[0] == 0 and (running or selected)
                ):
                    break
                continue
            future = 0.0
            if decision.forecast_step is not None:
                future = projected_blocks(req, decision.forecast_step)
            protected = policy in DEADLINE_POLICIES and (key[0] == 0 or key[1] <= state.deferral_s)
            if (running or selected) and not protected:
                if recovering and policy == "drain":
                    continue
                if decision.forecast_step is not None and projected + future > forecast_budget:
                    decision.forecast_deferred.append(req.request_id)
                    continue
            selected.append(req.request_id)
            free -= initial
            reserve -= bound
            tokens -= req.input_tokens
            projected += future
            if len(selected) == state.slots:
                break
        return decision

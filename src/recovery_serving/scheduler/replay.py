"""Single-device logical-clock replay for testing admission independently of CUDA."""

import math
from dataclasses import asdict, dataclass
from time import perf_counter_ns

from ..precision import PrecisionMode, RestoreStep
from ..workload import Request
from .admission import (
    ADMISSION_POLICIES,
    AdmissionState,
    OnlineRequest,
    RecoveryAwareScheduler,
    blocks,
    canonical_policy,
)


@dataclass(frozen=True)
class ReplaySettings:
    block_tokens: int
    high_blocks: int
    low_blocks: int
    staging_blocks: int
    max_batch: int
    batch_tokens: int
    max_new_tokens: int
    down_queue: int
    up_queue: int
    min_low_s: float
    restore_s: float
    lookahead: int
    max_wait_s: float
    followup_s: float
    sustain_s: float
    long_output_tokens: int
    quantile: float = 0.8
    queue_timeout_s: float | None = None

    def __post_init__(self):
        for name in (
            "block_tokens",
            "high_blocks",
            "low_blocks",
            "max_batch",
            "batch_tokens",
            "max_new_tokens",
            "down_queue",
            "lookahead",
            "long_output_tokens",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"replay.{name} must be a positive integer")
        if (
            type(self.staging_blocks) is not int
            or not 0 <= self.staging_blocks < self.high_blocks <= self.low_blocks
        ):
            raise ValueError("require 0 <= staging_blocks < high_blocks <= low_blocks")
        if type(self.up_queue) is not int or not 0 <= self.up_queue < self.down_queue:
            raise ValueError("require 0 <= up_queue < down_queue")
        if self.max_batch > self.batch_tokens:
            raise ValueError("each running request needs a decode token in the batch budget")
        for name in ("min_low_s", "restore_s", "max_wait_s", "followup_s", "sustain_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"replay.{name} must be finite and nonnegative")
        if self.max_wait_s <= 0 or not 0 < self.quantile <= 1:
            raise ValueError("invalid aging threshold or length quantile")
        if self.queue_timeout_s is not None and not (
            math.isfinite(self.queue_timeout_s) and self.queue_timeout_s > 0
        ):
            raise ValueError("queue_timeout_s must be finite and positive")


@dataclass(frozen=True)
class StepTiming:
    """Seconds for one mixed iteration. Coefficients can be fitted to device profiles."""

    step_s: float
    prefill_token_s: float
    decode_request_s: float
    decode_context_token_s: float = 0.0

    def __post_init__(self):
        if self.step_s <= 0 or any(not math.isfinite(v) or v < 0 for v in vars(self).values()):
            raise ValueError("timing coefficients must be finite and nonnegative, with step_s > 0")

    def step(self, prefill_tokens: int, decodes: int, context_tokens: int) -> float:
        return (
            self.step_s
            + self.prefill_token_s * prefill_tokens
            + self.decode_request_s * decodes
            + self.decode_context_token_s * context_tokens
        )

    def service(self, req: OnlineRequest, remaining: int) -> float:
        # Full prefill emits the first token. Later decode steps read the growing context.
        decodes = remaining - 1
        contexts = decodes * (req.input_tokens + 1) + decodes * (decodes - 1) / 2
        return (
            self.step(req.input_tokens, 0, 0)
            + decodes * (self.step_s + self.decode_request_s)
            + contexts * self.decode_context_token_s
        )


@dataclass(frozen=True)
class ReplayLayer:
    """One declared step of an ordered capacity path in the serialized reference replay."""

    name: str
    capacity_blocks: int
    drop_extra_blocks: int
    restore_extra_blocks: int
    drop_s: float
    restore_s: float
    timing: StepTiming
    restore_trigger_blocks: int | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("each replay layer needs a name")
        if any(
            type(n) is not int or n < 0
            for n in (self.capacity_blocks, self.drop_extra_blocks, self.restore_extra_blocks)
        ):
            raise ValueError("layer capacities and extra backing must be nonnegative blocks")
        if any(not math.isfinite(t) or t < 0 for t in (self.drop_s, self.restore_s)):
            raise ValueError("layer replacement durations must be finite and nonnegative")


@dataclass
class Record:
    request: Request
    started: float | None = None
    first: float | None = None
    last: float | None = None
    terminal: float | None = None
    status: str = "unfinished"
    reason: str = ""
    generated: int = 0
    low_tokens: int = 0

    def view(self, block_tokens: int) -> OnlineRequest:
        r = self.request
        live = 0 if self.started is None else blocks(r.input_tokens + self.generated, block_tokens)
        return OnlineRequest(
            r.request_id, r.arrival_s, r.deadline_s, r.input_tokens, self.generated, live
        )

    def row(self, horizon: float) -> dict:
        r = self.request
        stop = self.terminal if self.terminal is not None else horizon
        return {
            **r.to_dict(),
            "status": self.status,
            "reason": self.reason,
            "started_s": self.started,
            "finished_s": self.terminal,
            "generated_tokens": self.generated,
            "low_tokens": self.low_tokens,
            "queue_s": None if self.started is None else self.started - r.arrival_s,
            "observed_wait_s": (stop if self.started is None else self.started) - r.arrival_s,
            "ttft_s": None if self.first is None else self.first - r.arrival_s,
            "e2e_s": self.terminal - r.arrival_s if self.status == "ok" else None,
            "deadline_met": self.status == "ok" and self.terminal <= r.deadline_s,
        }


@dataclass
class ReplayResult:
    rows: list[dict]
    gaps: list[float]
    transitions: list[tuple[float, str]]
    decision_ns: list[int]


class Replay:
    """Aggregate elastic cache with a serialized restore, for the CPU reference fixture."""

    def __init__(
        self, trace, horizon, settings, timings, scheduler, mode, policy, emit, *, layers=None
    ):
        if mode not in {"dynamic", "high", "low"} or not math.isfinite(horizon) or horizon <= 0:
            raise ValueError("invalid replay mode or observation horizon")
        policy = canonical_policy(policy)
        if policy not in ADMISSION_POLICIES:
            raise ValueError("invalid replay admission policy")
        seen = set()
        previous = 0.0
        for request in trace:
            if (
                request.request_id in seen
                or not previous <= request.arrival_s <= horizon
                or not math.isfinite(request.deadline_s)
                or request.deadline_s < request.arrival_s
                or min(request.input_tokens, request.output_tokens) < 1
            ):
                raise ValueError(
                    "trace requires unique IDs, ordered in-window arrivals, valid lengths and deadlines"
                )
            seen.add(request.request_id)
            previous = request.arrival_s
        self.s: ReplaySettings = settings
        self.timings: dict[str, StepTiming] = timings
        self.scheduler: RecoveryAwareScheduler = scheduler
        self.policy, self.device_mode, self.emit = policy, mode, emit
        if layers is None:
            # Legacy fixture models the selected weights as one atomic group.
            layers = [
                ReplayLayer(
                    "reference-weights",
                    settings.low_blocks,
                    0,
                    settings.low_blocks - settings.high_blocks + settings.staging_blocks,
                    0.0,
                    settings.restore_s,
                    timings["low"],
                )
            ]
        if not layers or len({layer.name for layer in layers}) != len(layers):
            raise ValueError("supply a nonempty path with distinct layer names")
        self.layers = tuple(layers)
        self.capacities = (settings.high_blocks, *(layer.capacity_blocks for layer in layers))
        if self.capacities[-1] != settings.low_blocks:
            raise ValueError("last layer capacity must equal low_blocks")
        self.restores = tuple(
            RestoreStep(
                layer.name,
                layer.capacity_blocks,
                before,
                layer.restore_extra_blocks,
                trigger_blocks=min(
                    before - layer.drop_extra_blocks,
                    layer.restore_trigger_blocks
                    if layer.restore_trigger_blocks is not None
                    else before,
                ),
            )
            for layer, before in zip(layers, self.capacities)
        )
        if any(step.live_limit_blocks < 0 for step in self.restores) or any(
            layer.drop_extra_blocks > before for layer, before in zip(layers, self.capacities)
        ):
            raise ValueError("layer replacement must fit the empty device in both directions")
        self.level = len(layers) if mode == "low" else 0
        self.ceiling = settings.high_blocks if mode == "high" else settings.low_blocks
        self.horizon = horizon
        self.records = [Record(r) for r in trace]
        self.next_arrival = 0
        self.waiting = {}
        self.active = {}
        self.now = 0.0
        self.low_since = 0.0
        self.restore_intent = False
        self.memory_is_eligible = None
        self.transitions = []
        self.decisions = []
        self.gaps = []

    @property
    def mode(self):
        return PrecisionMode.LOW if self.level else PrecisionMode.HIGH

    @property
    def next_restore(self):
        return (
            self.restores[self.level - 1] if self.device_mode == "dynamic" and self.level else None
        )

    def event(self, kind, **fields):
        if kind in {
            "low_active",
            "restore_requested",
            "memory_eligible",
            "transfer_started",
            "transfer_finished",
            "high_ready",
        }:
            self.transitions.append((self.now, kind))
        self.emit({"t_s": self.now, "event": kind, "mode": self.mode.value, **fields})

    def bound(self, req: Request) -> int:
        return blocks(req.input_tokens + self.s.max_new_tokens, self.s.block_tokens)

    def advance(self, now):
        """Arrivals are open-loop, including during a step, a restore or idle time."""
        while self.next_arrival < len(self.records):
            record = self.records[self.next_arrival]
            r = record.request
            if r.arrival_s > now:
                break
            self.next_arrival += 1
            self.now = r.arrival_s
            self.event("request_arrived", request_id=r.request_id)
            if r.input_tokens > self.s.batch_tokens or self.bound(r) > self.ceiling:
                record.status, record.terminal = "rejected", self.now
                record.reason = (
                    "prompt_budget"
                    if r.input_tokens > self.s.batch_tokens
                    else "public_growth_reserve"
                )
                self.event("request_rejected", request_id=r.request_id, reason=record.reason)
            else:
                self.waiting[r.request_id] = record
        self.now = now
        if self.s.queue_timeout_s is not None:
            for rid, record in list(self.waiting.items()):
                expiry = record.request.arrival_s + self.s.queue_timeout_s
                if expiry <= now:
                    self.waiting.pop(rid)
                    record.status, record.terminal, record.reason = (
                        "timed_out",
                        expiry,
                        "queue_timeout",
                    )
                    self.event("request_timed_out", request_id=rid, expired_s=expiry)

    def update_eligibility(self, next_live: int) -> bool:
        eligible = next_live <= self.next_restore.physical_live_limit_blocks
        if eligible != self.memory_is_eligible:
            self.event(
                "memory_eligible" if eligible else "memory_ineligible", next_step_blocks=next_live
            )
            self.memory_is_eligible = eligible
        return eligible

    def update_mode(self, next_live):
        """Return True when a restore consumed this boundary, including at zero copy time."""
        if self.device_mode != "dynamic":
            return False
        s = self.s
        capacity = self.capacities[self.level]
        # These queue thresholds are fixture controls. A device controller supplies its own intent.
        waiting_prefill = (
            max(
                (blocks(r.request.input_tokens + 1, s.block_tokens) for r in self.waiting.values()),
                default=0,
            )
            if not self.active
            else 0
        )
        next_layer = self.layers[self.level] if self.level < len(self.layers) else None
        if next_layer is not None and (
            max(next_live, waiting_prefill) > capacity - next_layer.drop_extra_blocks
            or len(self.waiting) >= s.down_queue
        ):
            layer = next_layer
            live_now = sum(r.view(s.block_tokens).live_blocks for r in self.active.values())
            if live_now + layer.drop_extra_blocks <= capacity:
                return self.replace_layer(self.level + 1, layer, layer.drop_s)
            if next_live > capacity:
                raise ValueError("active decode and drop destination cannot fit the declared path")
            # A prefill can wait until running requests free the drop destination.
            return False
        step = self.next_restore
        if step is None:
            return False
        eligible = self.update_eligibility(next_live)
        intent = (
            len(self.waiting) <= s.up_queue
            and self.now >= self.low_since + s.min_low_s
            and waiting_prefill <= step.next_capacity_blocks
        )
        if intent != self.restore_intent:
            self.event("restore_requested" if intent else "restore_cancelled", target=step.target)
            self.restore_intent = intent
        if not intent or not eligible or next_live > step.live_limit_blocks:
            return False
        layer = self.layers[self.level - 1]
        return self.replace_layer(self.level - 1, layer, layer.restore_s)

    def replace_layer(self, target, layer, duration):
        """Freeze admissions through the copy. Only its commit changes the usable capacity."""
        old = self.level
        restoring = target < old
        extra = layer.restore_extra_blocks if restoring else layer.drop_extra_blocks
        self.event(
            "layer_copy_started",
            layer=layer.name,
            source_q=old,
            target_q=target,
            extra_blocks=extra,
            capacity_blocks=self.capacities[old],
        )
        if restoring:
            self.event("transfer_started", target=layer.name)
        end = self.now + duration
        self.advance(min(end, self.horizon))
        if end <= self.horizon:
            self.level = target
            self.low_since = self.now
            self.memory_is_eligible = None
            self.restore_intent = False
            self.event(
                "layer_committed",
                layer=layer.name,
                source_q=old,
                target_q=target,
                capacity_blocks=self.capacities[target],
                restore_limit_blocks=self.next_restore.live_limit_blocks
                if self.next_restore
                else None,
            )
            if restoring:
                self.event("transfer_finished", target=layer.name)
            if target == 0:
                self.event("high_ready")
            elif old == 0:
                self.event("low_active")
        return True

    def run(self) -> ReplayResult:
        s = self.s
        self.event(
            "initial_mode", high_target_blocks=self.restores[0].live_limit_blocks, q=self.level
        )
        self.advance(0.0)
        while self.now < self.horizon:
            old = list(self.active.values())
            running = [r.view(s.block_tokens) for r in old]
            next_live = sum(
                blocks(r.input_tokens + r.generated + 1, s.block_tokens) for r in running
            )
            if self.update_mode(next_live):
                continue
            if not old and not self.waiting:
                wake = self.horizon
                if self.next_arrival < len(self.records):
                    wake = min(wake, self.records[self.next_arrival].request.arrival_s)
                dwell_end = self.low_since + s.min_low_s
                if (
                    self.device_mode == "dynamic"
                    and self.mode == PrecisionMode.LOW
                    and self.now < dwell_end
                ):
                    wake = min(wake, dwell_end)
                self.advance(wake)
                continue
            capacity = self.capacities[self.level]
            reserved = sum(self.bound(r.request) for r in old)
            timing = self.layers[self.level - 1].timing if self.level else self.timings["high"]
            context = sum(r.input_tokens + r.generated for r in running)
            drop_reserve = (
                self.layers[self.level].drop_extra_blocks
                if self.device_mode == "dynamic" and self.level < len(self.layers)
                else 0
            )
            state = AdmissionState(
                self.now,
                self.mode,
                self.restore_intent,
                s.max_batch - len(old),
                s.batch_tokens - len(old),
                capacity - next_live - drop_reserve,
                self.ceiling - reserved,
                s.high_blocks - s.staging_blocks,
                s.block_tokens,
                s.max_new_tokens,
                timing.step(0, len(old), context),
                next_restore=self.next_restore,
                hold_low_precision=self.next_restore is not None
                and len(self.waiting) >= s.down_queue,
            )
            waiting = [r.view(s.block_tokens) for r in self.waiting.values()]
            started = perf_counter_ns()
            decision = self.scheduler.plan(waiting, running, state, timing.service, self.policy)
            self.decisions.append(perf_counter_ns() - started)
            selected = decision.admitted
            if waiting:
                self.event(
                    "admission_decision",
                    q=self.level,
                    restore_target=self.next_restore.target if self.next_restore else None,
                    hold_low_precision=state.hold_low_precision,
                    **asdict(decision),
                )
            prefill = 0
            for rid in selected:
                record = self.waiting.pop(rid)
                self.active[rid] = record
                record.started = self.now
                prefill += record.request.input_tokens
                reserved += self.bound(record.request)
                next_live += blocks(record.request.input_tokens + 1, s.block_tokens)
                self.event("request_admitted", request_id=rid)
            if not self.active or next_live > capacity or reserved > self.ceiling:
                raise RuntimeError("admission violated progress or capacity guard")
            if self.device_mode == "dynamic" and self.mode == PrecisionMode.LOW:
                self.update_eligibility(next_live)
            self.event(
                "iteration_started",
                q=self.level,
                next_restore=self.next_restore.target if self.next_restore else None,
                restore_limit_blocks=self.next_restore.live_limit_blocks
                if self.next_restore
                else None,
                prefill_tokens=prefill,
                decode_requests=len(old),
                peak_blocks=next_live,
                capacity_blocks=capacity,
                reserved_blocks=reserved,
            )
            end = self.now + timing.step(prefill, len(old), context)
            self.advance(min(end, self.horizon))
            if end > self.horizon:
                break
            live = next_live
            for rid, record in list(self.active.items()):
                if record.first is None:
                    record.first = self.now
                    self.event("first_token", request_id=rid)
                else:
                    self.gaps.append(self.now - record.last)
                record.last = self.now
                record.generated += 1
                record.low_tokens += int(self.mode == PrecisionMode.LOW)
                if record.generated == min(record.request.output_tokens, s.max_new_tokens):
                    record.status = (
                        "ok"
                        if record.generated == record.request.output_tokens
                        else "length_limited"
                    )
                    record.terminal = self.now
                    if record.status == "length_limited":
                        record.reason = "max_new_tokens"
                    self.active.pop(rid)
                    live -= blocks(record.request.input_tokens + record.generated, s.block_tokens)
                    reserved -= self.bound(record.request)
                    self.event("request_finished", request_id=rid, status=record.status)
            self.event(
                "iteration_finished",
                live_blocks=live,
                peak_blocks=next_live,
                reserved_blocks=reserved,
                capacity_blocks=capacity,
                queued=len(self.waiting),
                active=len(self.active),
            )
        return ReplayResult(
            [r.row(self.horizon) for r in self.records], self.gaps, self.transitions, self.decisions
        )

"""Request-driven serial discrete-event replay on the accepted incremental q path."""

import math
from dataclasses import asdict, dataclass, field

from .artifacts import canonical_hash, require
from .control import Controller, ControllerConfig, Observation
from .costs import OperationCosts, TransitionCosts, UnsupportedShape
from .events import EventLoop, Recorder, TransitionExecutor
from .memory import MemoryLedger, block_count


@dataclass(frozen=True)
class Request:
    request_id: str
    arrival_ms: float
    prompt_tokens: int
    max_new_tokens: int
    deadline_ms: float | None = None
    ttft_slo_ms: float | None = None


@dataclass
class RequestState:
    request: Request
    status: str = "not_arrived"
    reason: str = ""
    admitted_ms: float | None = None
    first_token_ms: float | None = None
    completed_ms: float | None = None
    cached_tokens: int = 0
    generated_tokens: int = 0
    last_scheduled_ms: float = -1.0
    token_times_ms: list = field(default_factory=list)
    token_q: list = field(default_factory=list)


@dataclass(frozen=True)
class SimulationConfig:
    scenario: str = "page_remapped"
    mode: str = "dynamic"
    fixed_q: int = 0
    timing_basis: str = "host"
    reader_delay_ms: float = 0.0
    detach_delay_ms: float = 0.1
    mapping_delay_ms: float = 0.1
    max_events: int = 1000000
    controller: ControllerConfig = field(default_factory=ControllerConfig)

    def __post_init__(self):
        if self.mode not in ("dynamic", "static_fp16", "static_awq", "static_q"):
            raise ValueError("Unknown simulation mode")
        if not 0 <= self.fixed_q <= 28 or self.max_events < 1:
            raise ValueError("Invalid q/event bound")


def read_workload(document):
    """Separate privileged replay outcomes before exposing requests to the controller."""
    require(document.get("schema_version") == 1, "Unsupported workload schema")
    horizon = document.get("horizon_ms")
    require(isinstance(horizon, (int, float)) and math.isfinite(horizon) and horizon > 0, "Horizon")
    requests, outcomes = [], {}
    for row in document["requests"]:
        row = dict(row)
        realized = row.pop("replay_new_tokens")
        req = Request(**row)
        require(isinstance(req.request_id, str) and req.request_id, "Request ID required")
        require(req.request_id not in outcomes, "Duplicate request ID")
        require(
            isinstance(req.arrival_ms, (int, float))
            and math.isfinite(req.arrival_ms)
            and req.arrival_ms >= 0,
            "Arrival",
        )
        for name in ("prompt_tokens", "max_new_tokens"):
            require(type(getattr(req, name)) is int, "Token lengths must be integers")
        require(type(realized) is int and realized >= 1, "Replay length must be positive")
        require(
            realized <= req.max_new_tokens or req.max_new_tokens <= 0,
            "Replay exceeds max_new_tokens",
        )
        for name in ("deadline_ms", "ttft_slo_ms"):
            v = getattr(req, name)
            require(
                v is None or (isinstance(v, (int, float)) and math.isfinite(v) and v >= 0), "SLO"
            )
        requests.append(req)
        outcomes[req.request_id] = realized
    return sorted(requests, key=lambda r: (r.arrival_ms, r.request_id)), outcomes, float(horizon)


class Simulator:
    """FCFS correctness baseline; final admission-policy comparisons remain a later step.

    Equal-context active subsets use oldest-last-service round robin. Prefill and
    decode alternate when both are available. The resident pool has no batch-cap limit.
    """

    def __init__(self, artifacts, workload, config=None):
        self.artifacts, self.config = artifacts, config or SimulationConfig()
        self.requests, self._replay_lengths, self.horizon = read_workload(workload)
        self.workload_hash = canonical_hash(workload)
        self.states = {r.request_id: RequestState(r) for r in self.requests}
        self.waiting = []
        self.loop = EventLoop()
        c = self.config
        initial = {"dynamic": 0, "static_fp16": 0, "static_awq": 28, "static_q": c.fixed_q}[c.mode]
        self.memory = MemoryLedger(artifacts.spec, c.scenario, initial)
        self.recorder = Recorder(self.loop, self.memory)
        self.costs = OperationCosts(artifacts.cost_rows, c.timing_basis)
        self.transition_costs = TransitionCosts(artifacts.switch_rows)
        self.controller = Controller([self.memory.capacity(q) for q in range(29)], c.controller)
        self.executor = TransitionExecutor(
            self.loop,
            self.memory,
            self.recorder,
            artifacts.spec["layer_order"],
            self.transition_costs,
            self._committed,
            c.reader_delay_ms,
            c.detach_delay_ms,
            c.mapping_delay_ms if c.scenario == "page_remapped" else 0.0,
        )
        self.compute_busy = False
        self.compute_intervals = []
        self.operations = []
        self.prefer_prefill = True
        self.drop_goal = None
        self.eligible = False
        self.tick_pending = False
        self.stop_reason = "horizon"
        self.rejections = self._coverage_check()
        self.recorder.emit("initial")
        for req in self.requests:
            self.loop.schedule(req.arrival_ms, 1, lambda r=req: self._arrival(r))
        self.loop.schedule(self.horizon, 4, lambda: None)

    def _coverage_check(self):
        limits = self.artifacts.spec["workload_limits"]
        q_values = range(29) if self.config.mode == "dynamic" else [self.memory.q]
        errors = {}
        for r in self.requests:
            if not (
                1 <= r.prompt_tokens <= limits["max_prompt_tokens"]
                and 1 <= r.max_new_tokens <= limits["max_new_tokens"]
                and r.prompt_tokens + r.max_new_tokens <= limits["max_context_tokens"]
            ):
                errors[r.request_id] = "unsupported_limits"
                continue
            # Singleton fallback must exist at every reachable q. No silent padding.
            try:
                for q in q_values:
                    self.costs.duration(q, "prefill", 1, r.prompt_tokens)
                    if r.max_new_tokens > 1:
                        self.costs.duration(q, "decode", 1, r.prompt_tokens)
                        self.costs.duration(q, "decode", 1, r.prompt_tokens + r.max_new_tokens - 2)
            except UnsupportedShape as exc:
                errors[r.request_id] = f"unsupported_shape: {exc}"
        return errors

    def _arrival(self, req):
        state = self.states[req.request_id]
        if req.request_id in self.rejections:
            state.status = "unsupported"
            state.reason = self.rejections[req.request_id]
            self.recorder.emit(
                "request_unsupported", request_id=req.request_id, reason=state.reason
            )
        else:
            state.status = "waiting"
            self.waiting.append(req.request_id)
            self.waiting.sort(key=lambda i: (self.states[i].request.arrival_ms, i))
            self.recorder.emit(
                "request_arrived",
                request_id=req.request_id,
                transition_in_flight=self.executor.active is not None,
            )

    def _active(self):
        return [s for s in self.states.values() if s.status == "active"]

    def _lifetime_blocks(self, state):
        r = state.request
        return block_count(r.prompt_tokens + r.max_new_tokens)

    def _lifetime_total(self):
        return sum(
            self._lifetime_blocks(s)
            for s in self.states.values()
            if s.status in ("active", "prefilling")
        )

    def _lifetime_capacity(self):
        return self.memory.capacity(28 if self.config.mode == "dynamic" else self.memory.q)

    def _choose_size(self, phase, length, candidates):
        for size in (8, 4, 2, 1):
            if size <= len(candidates):
                try:
                    self.costs.duration(self.memory.q, phase, size, length)
                    return candidates[:size]
                except UnsupportedShape:
                    continue
        return []

    def _decode_candidate(self):
        active = sorted(
            self._active(),
            key=lambda s: (s.last_scheduled_ms, s.request.arrival_ms, s.request.request_id),
        )
        if not active:
            return []
        length = active[0].cached_tokens
        return self._choose_size("decode", length, [s for s in active if s.cached_tokens == length])

    def _prefill_candidate(self):
        if not self.waiting:
            return []
        length = self.states[self.waiting[0]].request.prompt_tokens
        candidates, reservation = [], self._lifetime_total()
        for req_id in self.waiting:
            state = self.states[req_id]
            if state.request.prompt_tokens != length:
                break
            reservation += self._lifetime_blocks(state)
            if reservation > self._lifetime_capacity():
                break
            candidates.append(state)
            if len(candidates) == self.artifacts.spec["workload_limits"]["batch_cap"]:
                break
        return self._choose_size("prefill", length, candidates)

    def _mandatory_need(self, decode=None):
        live = self.memory.snapshot(self.loop.now)["live_blocks"]
        # N_need follows the next supported decode batch, never its hidden output length.
        selected = self._decode_candidate() if decode is None else decode
        growth = sum(
            block_count(s.cached_tokens + 1) - len(self.memory.owned(s.request.request_id))
            for s in selected
        )
        return live + growth

    def _observation(self, prefill, decode):
        mandatory = self._mandatory_need(decode)
        need = mandatory + sum(block_count(s.request.prompt_tokens) for s in prefill)
        oldest = max(
            (self.loop.now - self.states[i].request.arrival_ms for i in self.waiting), default=0.0
        )
        memory_blocked = bool(prefill) and (
            need > self.memory.capacity(self.memory.q)
            or not self._prefill_preserves_staging(prefill)
        )
        blocked_wait = (
            max((self.loop.now - s.request.arrival_ms for s in prefill), default=0.0)
            if memory_blocked
            else 0.0
        )
        return Observation(
            need, mandatory, oldest, blocked_wait, bool(prefill) and not decode and memory_blocked
        )

    def _prefill_preserves_staging(self, batch):
        if self.config.mode != "dynamic" or self.memory.q == 28:
            return True
        # An admission must leave an actual route to a lower configuration.
        # Empty blocks may be detached; live blocks and the next decode growth may not.
        live_after = self.memory.snapshot(self.loop.now)["live_blocks"]
        live_after += sum(
            block_count(s.cached_tokens + 1) - len(self.memory.owned(s.request.request_id))
            for s in self._active()
        )
        live_after += sum(block_count(s.request.prompt_tokens + 1) for s in batch)
        m = self.memory
        charge = (
            m.layout["W_bytes"][m.q]
            + live_after * m.spec["kv_block_bytes"]
            + m.spec["R_bytes"]
            + m.spec["H_bytes"]
            + m.layout["D_drop_bytes"][m.q + 1]
        )
        return charge <= m.spec["B_bytes"]

    def _full_restore_feasible(self, need):
        m = self.memory
        if need > m.capacity(0):
            return False
        for source in range(m.q, 0, -1):
            charge = (
                m.layout["W_bytes"][source]
                + m.layout["D_restore_bytes"][source]
                + need * m.spec["kv_block_bytes"]
                + m.spec["R_bytes"]
                + m.spec["H_bytes"]
            )
            if charge > m.spec["B_bytes"]:
                return False
        return all(b.readers_until_ms <= self.loop.now for b in m.blocks.values())

    def _committed(self, transition):
        self.controller.reset()
        if self.drop_goal is not None and self.memory.q >= self.drop_goal:
            self.drop_goal = None

    def _schedule_idle(self):
        if self.tick_pending:
            return
        pending_work = (
            self.waiting or self._active() or (self.config.mode == "dynamic" and self.memory.q > 0)
        )
        if not pending_work:
            return
        self.tick_pending = True

        def tick():
            self.tick_pending = False
            if not self.compute_busy and self.executor.active is None:
                self.eligible = True
                self.recorder.emit("idle_tick")

        self.loop.schedule(self.loop.now + self.config.controller.idle_tick_ms, 2, tick)

    def _decide(self):
        eligible, self.eligible = self.eligible, False
        if self.loop.now >= self.horizon or self.compute_busy:
            return
        if self.executor.active is not None:
            self.executor.cancel_for_mandatory_pressure(self._mandatory_need())
            return
        decode, prefill = self._decode_candidate(), self._prefill_candidate()
        obs = self._observation(prefill, decode)
        q = self.memory.q
        if self.config.mode == "dynamic":
            decision = self.controller.observe(q, obs, self.loop.now if eligible else None)
            next_feasible = False
            if q:
                next_feasible = self.memory.transition_plan(
                    q - 1, self.loop.now, obs.mandatory_need_blocks
                )["physically_feasible_now"]
            self.recorder.emit(
                "controller_observation",
                need_blocks=obs.need_blocks,
                mandatory_need_blocks=obs.mandatory_need_blocks,
                oldest_queue_wait_ms=obs.oldest_queue_wait_ms,
                memory_blocked_wait_ms=obs.memory_blocked_wait_ms,
                persistence_advanced=eligible,
                next_restore_physically_feasible=next_feasible,
                full_restore_physically_feasible=self._full_restore_feasible(
                    obs.mandatory_need_blocks
                ),
                **decision,
            )
            if self.drop_goal is not None and q < self.drop_goal:
                target, reason = q + 1, "continue_drop_path"
            elif decision["target"] is not None:
                chosen = decision["target"]
                if chosen > q:
                    self.drop_goal = chosen
                target, reason = q + (1 if chosen > q else -1), decision["reason"]
            else:
                target, reason = None, None
            if target is not None:
                # A multi-layer drop traverses safe intermediates before proposed
                # new work is admitted; it need only retain existing live KV here.
                need = (
                    self.memory.snapshot(self.loop.now)["live_blocks"]
                    if target > q
                    else obs.mandatory_need_blocks
                )
                if self.executor.start(target, need, reason):
                    return
                if target > q:
                    self.drop_goal = None
        candidates = (
            [("prefill", prefill), ("decode", decode)]
            if self.prefer_prefill
            else [("decode", decode), ("prefill", prefill)]
        )
        for phase, batch in candidates:
            if not batch:
                continue
            count = sum(
                block_count(s.request.prompt_tokens)
                if phase == "prefill"
                else block_count(s.cached_tokens + 1) - len(self.memory.owned(s.request.request_id))
                for s in batch
            )
            live = self.memory.snapshot(self.loop.now)["live_blocks"]
            if phase == "prefill" and live + count + (
                obs.mandatory_need_blocks - live
            ) > self.memory.capacity(q):
                continue
            if phase == "prefill" and not self._prefill_preserves_staging(batch):
                self.recorder.emit(
                    "prefill_deferred_to_preserve_drop_staging",
                    request_ids=[s.request.request_id for s in batch],
                )
                continue
            if self.memory.can_allocate(count, self.loop.now):
                self._start_operation(phase, batch)
                return
        if decode and obs.mandatory_need_blocks > self.memory.capacity(q):
            self.stop_reason = "invalid_progress_mandatory_growth_or_staging"
            self.recorder.emit("progress_failure", reason=self.stop_reason)
            return
        if self.waiting:
            self.recorder.emit(
                "admission_blocked",
                lifetime_reserved_blocks=self._lifetime_total(),
                lifetime_capacity_blocks=self._lifetime_capacity(),
                need_blocks=obs.need_blocks,
            )
        self._schedule_idle()

    def _start_operation(self, phase, batch):
        self.executor.require_compute_ready()
        require(not self.compute_busy, "Concurrent compute forbidden")
        q = self.memory.q
        length = batch[0].request.prompt_tokens if phase == "prefill" else batch[0].cached_tokens
        require(
            all(
                (s.request.prompt_tokens if phase == "prefill" else s.cached_tokens) == length
                for s in batch
            ),
            "Heterogeneous batch",
        )
        duration = self.costs.duration(q, phase, len(batch), length)
        started = self.loop.now
        finished = started + duration
        self.compute_busy = True
        for s in batch:
            req_id = s.request.request_id
            target_tokens = s.request.prompt_tokens if phase == "prefill" else s.cached_tokens + 1
            require(
                target_tokens <= self.artifacts.spec["workload_limits"]["max_context_tokens"],
                "Context overrun",
            )
            count = block_count(target_tokens) - len(self.memory.owned(req_id))
            self.memory.allocate(req_id, count, started)
            s.last_scheduled_ms = started
            if phase == "prefill":
                self.waiting.remove(req_id)
                s.admitted_ms, s.status = started, "prefilling"
            self.memory.readers(req_id, finished)
            self.recorder.emit(
                "kv_allocated_for_operation",
                request_id=req_id,
                allocated_blocks=count,
                phase=phase,
                cached_tokens_before=s.cached_tokens,
            )
        require(self._lifetime_total() <= self._lifetime_capacity(), "Lifetime guard violated")
        operation = {
            "operation_id": len(self.operations),
            "phase": phase,
            "q": q,
            "batch": len(batch),
            "length": length,
            "started_ms": started,
            "finished_ms": finished,
            "duration_ms": duration,
            "request_ids": [s.request.request_id for s in batch],
            "basis": self.config.timing_basis,
        }
        self.operations.append(operation)
        self.compute_intervals.append((started, finished))
        self.recorder.emit("operation_started", **operation)
        self.prefer_prefill = phase == "decode"

        def complete():
            require(self.memory.q == q, "Configuration changed during a forward operation")
            self.compute_busy = False
            self.recorder.emit(
                "operation_completed", operation_id=operation["operation_id"], phase=phase
            )
            for s in batch:
                s.cached_tokens = (
                    s.request.prompt_tokens if phase == "prefill" else s.cached_tokens + 1
                )
                s.generated_tokens += 1
                s.token_times_ms.append(self.loop.now)
                s.token_q.append(q)
                if phase == "prefill":
                    s.first_token_ms = self.loop.now
                    s.status = "active"
                self.recorder.emit(
                    "token_ready",
                    request_id=s.request.request_id,
                    generated_tokens=s.generated_tokens,
                    cached_tokens=s.cached_tokens,
                    execution_q=q,
                )
                # Only this executor observes the realized future length.
                if s.generated_tokens == self._replay_lengths[s.request.request_id]:
                    s.status, s.completed_ms = "completed", self.loop.now
                    released = self.memory.release(s.request.request_id)
                    self.recorder.emit(
                        "request_completed",
                        request_id=s.request.request_id,
                        released_blocks=released,
                        weight_backing_reusable=False,
                    )
            if phase == "decode":
                self.eligible = True

        self.loop.schedule(finished, 0, complete)

    def run(self):
        processed = 0
        while self.loop.queue and self.loop.queue[0][0] <= self.horizon:
            self.loop.timestamp()
            self._decide()
            processed = len(self.recorder.events)
            if processed > self.config.max_events:
                self.stop_reason = "event_limit_censored"
                break
            if self.stop_reason.startswith("invalid_progress"):
                break
        self.memory.check()
        self.recorder.emit("run_finished", stop_reason=self.stop_reason)
        return self

    def manifest(self):
        return {
            "schema_version": 1,
            "measurement_kind": "profile_backed_cpu_simulation",
            "simulator_version": "0.1.0",
            "config": asdict(self.config),
            "config_sha256": canonical_hash(asdict(self.config)),
            "workload_content_sha256": self.workload_hash,
            "units": {"time": "ms", "memory": "bytes", "q": "AWQ prefix length"},
            "artifacts": self.artifacts.manifest(),
            "horizon_ms": self.horizon,
            "admission": "FCFS correctness diagnostic; lifetime guard shared across modes",
            "batching": "equal-context powers of two <=8; oldest-last-service; alternate full-prefill/decode",
            "resident_request_cap": None,
            "generated_token_convention": "prefill produces token 1; decode consumes previous token and produces next",
            "reader_delay_provenance": "explicit scenario delay; default zero because serial forwards finish before switching",
            "mapping_detachment_provenance": "assumed delays, not measured mapped-backend latency",
            "coverage_policy": "require singleton fallback at every reachable q; no padding/extrapolation",
            "transition_viability_admission_guard": "prefill must leave backing for next decode growth and next adjacent drop destination; otherwise defer",
            "event_order": "completions/commits/releases, arrivals by stable ID, controller tick, decision",
            "limitations": [
                "Independent GPU request-trace validation pending",
                "No asynchronous compute/copy overlap or heterogeneous/mixed-phase batching",
                "No semantic quality or scheduler improvement claim",
            ],
        }

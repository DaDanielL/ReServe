"""Run admission policies against the calibrated precision simulator's common guards."""

import math
from functools import lru_cache, partial
from itertools import takewhile

from reserve_sim.artifacts import AcceptedArtifacts, canonical_hash
from reserve_sim.engine import Simulator
from reserve_sim.memory import block_count

from ..precision import PrecisionMode, RestoreStep
from .admission import AdmissionState, LengthPredictor, OnlineRequest, RecoveryAwareScheduler
from .experiment import VARIANTS


def solo_service_s(costs, q, prompt_tokens, output_tokens):
    """Estimate a request's own high- or low-precision service on supported singleton shapes."""
    total_ms = costs.duration(q, "prefill", 1, prompt_tokens)
    total_ms += sum(
        costs.duration(q, "decode", 1, prompt_tokens + step) for step in range(output_tokens - 1)
    )
    return total_ms / 1000


def online_request(state):
    request = state.request
    return OnlineRequest(
        request.request_id,
        request.arrival_ms / 1000,
        math.inf if request.deadline_ms is None else request.deadline_ms / 1000,
        request.prompt_tokens,
        state.generated_tokens,
        block_count(state.cached_tokens),
    )


class ScheduledPrecisionReplay(Simulator):
    """The selector may propose prefill IDs. The simulator owns allocation and execution."""

    def __init__(self, artifacts, workload, config, variant, calibration):
        super().__init__(artifacts, workload, config)
        self.variant = variant
        self.policy = VARIANTS[variant][1]
        self.calibration = tuple(calibration)
        self.scheduler = RecoveryAwareScheduler(LengthPredictor(self.calibration), 16, 3.0)
        self.service_s = lru_cache(maxsize=4096)(partial(solo_service_s, self.costs))

    def _next_restore(self):
        m = self.memory
        q = m.q
        if q == 0 or self.config.mode != "dynamic":
            return None
        current = m.capacity(q)
        target = m.capacity(q - 1)
        destination = m.destination(q - 1)
        # Convert the exact byte allowance to blocks only after charging staging.
        source_limit = (m.spec["B_bytes"] - m.charged(D=destination, attached=0)) // m.spec[
            "kv_block_bytes"
        ]
        return RestoreStep(
            target=f"layer-{self.artifacts.spec['layer_order'][q - 1]}",
            current_capacity_blocks=current,
            next_capacity_blocks=target,
            peak_extra_blocks=current - source_limit,
            unreclaimable_empty_blocks=m.snapshot(self.loop.now)["pending_reader_blocks"],
            trigger_blocks=math.floor(self.config.controller.restore_fraction * target),
        )

    def _prefill_candidate(self):
        # Preserve the simulator's exact FCFS prefix and static-control traces.
        if not self.waiting or self.policy == "fcfs" or self.config.mode != "dynamic":
            return super()._prefill_candidate()

        waiting = [self.states[rid] for rid in self.waiting]
        running = self._active()
        public_caps = {
            state.request.request_id: state.request.max_new_tokens for state in (*waiting, *running)
        }
        q = self.memory.q
        now_ms = self.loop.now
        restore = self._next_restore()
        queue_age = now_ms - waiting[0].request.arrival_ms
        # A failed queue-age condition already vetoes restoration. Reopen admissions
        # so drain or forecast deferral cannot keep the controller in low precision.
        hold_low = self.drop_goal is not None or queue_age >= self.config.controller.queue_wait_ms
        limits = self.artifacts.spec["workload_limits"]
        unreserved = self._lifetime_capacity() - self._lifetime_total()
        state = AdmissionState(
            now_s=now_ms / 1000,
            mode=PrecisionMode.LOW if q else PrecisionMode.HIGH,
            recovery_pressure=restore is not None and not hold_low,
            slots=limits["batch_cap"],
            prefill_tokens=limits["batch_cap"] * limits["max_prompt_tokens"],
            # Form a proposal even when it cannot fit at the committed q. The controller
            # must observe such demand to trigger a drop. The executor still checks actual
            # free memory, mandatory decode growth, and drop staging before allocation.
            available_blocks=unreserved,
            reserve_blocks=unreserved,
            high_target_blocks=self.memory.capacity(0),
            block_tokens=16,
            max_new_tokens=max(public_caps.values()),
            next_restore=restore,
            hold_low_precision=hold_low,
            cache_lag_tokens=1,
            request_output_caps=public_caps,
        )
        service = self.service_s
        decision = self.scheduler.plan(
            [online_request(r) for r in waiting],
            [online_request(r) for r in running],
            state,
            lambda req, n: service(q, req.input_tokens, n),
            self.policy,
        )
        batch = []
        if decision.admitted:
            proposed = [self.states[rid] for rid in decision.admitted]
            length = proposed[0].request.prompt_tokens
            group = list(takewhile(lambda r: r.request.prompt_tokens == length, proposed))
            batch = self._choose_size("prefill", length, group)
        self.recorder.emit(
            "scheduler_proposal",
            policy=self.variant,
            proposed_request_ids=decision.admitted,
            prefill_candidate_ids=[r.request.request_id for r in batch],
            forecast_deferred_ids=decision.forecast_deferred,
            forecast_step=decision.forecast_step,
            restore_limit_blocks=decision.restore_limit_blocks,
            projected_running_blocks=decision.projected_running_blocks,
            oldest_wait_ms=queue_age,
            recovery_preferences_enabled=state.recovery_pressure,
        )
        return batch

    @property
    def measurement_kind(self):
        if isinstance(self.artifacts, AcceptedArtifacts):
            return "profile_backed_cpu_simulation"
        return "synthetic_timing_correctness_fixture"

    def manifest(self):
        manifest = super().manifest()
        manifest["measurement_kind"] = self.measurement_kind
        manifest["admission"] = self.variant
        if self.policy != "fcfs" and self.config.mode == "dynamic":
            manifest["scheduler"] = {
                "length_quantile": self.scheduler.predictor.quantile,
                "length_calibration_sha256": canonical_hash(self.calibration),
                "lookahead_decode_steps": self.scheduler.lookahead,
                "aging_s": self.scheduler.max_wait_s,
                "recovery_hold_escapes_at_ms": self.config.controller.queue_wait_ms,
                "deadline_cost": "operation-table singleton prefill plus predicted decodes at committed q",
                "prefill": "scheduler proposal, common homogeneous batcher and memory guards",
            }
        return manifest

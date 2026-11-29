"""Deterministic virtual clock and the transition executor shared by replay and fixtures."""

import heapq
from dataclasses import dataclass

from .artifacts import require


class EventLoop:
    def __init__(self):
        self.now = 0.0
        self.sequence = 0
        self.queue = []

    def schedule(self, at, priority, callback):
        require(at >= self.now, "Cannot schedule into the past")
        self.sequence += 1
        heapq.heappush(self.queue, (float(at), priority, self.sequence, callback))

    def timestamp(self):
        at = self.queue[0][0]
        self.now = at
        # Include zero-duration dependency events inserted while handling this timestamp.
        while self.queue and self.queue[0][0] == at:
            _, _, _, callback = heapq.heappop(self.queue)
            callback()


class Recorder:
    def __init__(self, loop, memory):
        self.loop, self.memory, self.events = loop, memory, []

    def emit(self, event, **details):
        self.memory.check()
        row = {
            "event_id": len(self.events),
            "time_ms": self.loop.now,
            "event": event,
            "scenario": self.memory.scenario,
            **self.memory.snapshot(self.loop.now),
            **details,
        }
        self.events.append(row)
        return row


@dataclass
class Transition:
    token: int
    source: int
    target: int
    plan: dict
    sample: dict
    layer: int
    phase: str = "waiting_readers"


class TransitionExecutor:
    """Serial executor: replacement cost includes preparation/copy/commit/release once."""

    def __init__(
        self,
        loop,
        memory,
        recorder,
        order,
        costs,
        on_commit,
        reader_delay_ms=0.0,
        detach_delay_ms=0.1,
        mapping_delay_ms=0.1,
    ):
        self.loop, self.memory, self.recorder = loop, memory, recorder
        self.order, self.costs, self.on_commit = order, costs, on_commit
        self.reader_delay_ms = reader_delay_ms
        self.detach_delay_ms = detach_delay_ms
        self.mapping_delay_ms = mapping_delay_ms
        self.active = None
        self.token = 0
        self.copy_intervals = []
        require(min(reader_delay_ms, detach_delay_ms, mapping_delay_ms) >= 0, "Negative delay")

    def start(self, target, need_live, reason):
        require(self.active is None, "Concurrent transitions forbidden")
        plan = self.memory.transition_plan(target, self.loop.now, need_live)
        if not plan["feasible"]:
            self.recorder.emit("transition_deferred_staging_or_target_capacity", target_q=target)
            return False
        source = self.memory.q
        layer = self.order[target - 1 if target > source else source - 1]
        direction = "fp16_to_awq" if target > source else "awq_to_fp16"
        sample = self.costs.sample(layer, direction)
        require(sample["duration_ms"] >= 0, "Negative transition time")
        self.token += 1
        tr = Transition(self.token, source, target, plan, sample, layer)
        self.active = tr
        self.recorder.emit(
            "transition_requested",
            target_q=target,
            source_q=source,
            layer=layer,
            destination_D_required_bytes=plan["D"],
            empty_blocks_to_detach=plan["detach"],
            cost_provenance=sample,
            reason=reason,
            admissions_frozen=True,
        )
        self.recorder.emit("prior_reader_pending", detach_allowed=False, commit_allowed=False)
        ready = max(plan["readers_ready_ms"], self.loop.now + self.reader_delay_ms)
        self.loop.schedule(ready, 0, lambda: self._readers(tr))
        return True

    def _readers(self, tr):
        if self.active is not tr:
            return
        self.recorder.emit("prior_reader_completed")
        tr.phase = "detaching"
        if tr.plan["detach_ids"]:
            self.loop.schedule(self.loop.now + self.detach_delay_ms, 0, lambda: self._detached(tr))
        else:
            self._reserved(tr)

    def _detached(self, tr):
        if self.active is not tr:
            return
        self.memory.detach(tr.plan["detach_ids"], self.loop.now)
        self.recorder.emit(
            "empty_backing_detached",
            detached_blocks=len(tr.plan["detach_ids"]),
            live_blocks_evicted=0,
            layout_assumption="declared detachable backing; no live KV moved",
        )
        self._reserved(tr)

    def _reserved(self, tr):
        if self.active is not tr:
            return
        self.memory.reserve(tr.target)
        self.recorder.emit("destination_reserved", target_q=tr.target)
        tr.phase = "reserved_before_copy"
        # Keep a cancellable pre-copy decision boundary at the same virtual timestamp.
        self.loop.schedule(self.loop.now, 3, lambda: self._copy(tr))

    def _copy(self, tr):
        if self.active is not tr:
            return
        tr.phase = "copying"
        duration = tr.sample["duration_ms"] + self.mapping_delay_ms
        self.copy_intervals.append((self.loop.now, self.loop.now + duration))
        self.recorder.emit(
            "destination_reserved_copy_started",
            committed_q_still=tr.source,
            source_backing_still_charged=True,
            target_q=tr.target,
            layer=tr.layer,
            charged_transition_ms=duration,
            assumed_mapping_delay_ms=self.mapping_delay_ms,
            interval_scope="entire post-reader synchronous replacement, not raw GPU copy alone",
        )
        self.loop.schedule(self.loop.now + duration, 0, lambda: self._finish(tr))

    def _finish(self, tr):
        require(self.active is tr and tr.phase == "copying", "Premature commit")
        self.recorder.emit("copy_completed", committed_q_still=tr.source, target_q=tr.target)
        self.memory.commit(tr.target)
        self.active = None
        self.recorder.emit(
            "assignment_committed_old_backing_released",
            previous_q=tr.source,
            target_q=tr.target,
            layer=tr.layer,
        )
        self.on_commit(tr)

    def cancel_for_mandatory_pressure(self, mandatory_need):
        tr = self.active
        if tr is None or tr.target > tr.source or mandatory_need <= self.memory.capacity(tr.target):
            return False
        if tr.phase == "copying":
            self.recorder.emit("restore_atomic_finish_required", target_q=tr.target)
            return False
        if self.memory.reservation_target is not None:
            self.memory.cancel_reservation()
        self.active = None
        self.recorder.emit("restore_cancelled_before_copy", target_q=tr.target)
        return True

    def require_compute_ready(self):
        require(
            self.active is None and self.memory.reservation_target is None,
            "Compute cannot read a layer before transition readiness",
        )

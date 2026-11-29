"""The hand-checked episode uses the same clock, memory, controller and executor as requests."""

from .artifacts import require
from .control import Controller, Observation
from .events import EventLoop, Recorder, TransitionExecutor
from .memory import MemoryLedger


class FixtureCosts:
    def __init__(self, duration_ms=5.0):
        self.duration_ms = duration_ms

    def sample(self, layer, direction):
        return {"duration_ms": self.duration_ms, "source": "hand fixture; illustrative units"}


def fixture_spec():
    return {
        "B_bytes": 400,
        "R_bytes": 180,
        "H_bytes": 20,
        "kv_block_bytes": 1,
        "scenarios": {
            "fixture": {
                "W_bytes": [100, 70, 40],
                "D_drop_bytes": [0, 50, 50],
                "D_restore_bytes": [0, 50, 50],
            }
        },
    }


def recovery_fixture(expected=None):
    loop = EventLoop()
    memory = MemoryLedger(fixture_spec(), "fixture", 2)
    for name, count in (("a", 60), ("b", 20), ("c", 65)):
        memory.allocate(name, count, 0)
    record = Recorder(loop, memory)
    control = Controller([memory.capacity(q) for q in range(3)])
    executor = TransitionExecutor(
        loop, memory, record, [0, 1], FixtureCosts(), lambda _: control.reset(), 2.0, 0.1, 0.0
    )
    record.emit("initial")

    def release(name):
        memory.release(name)
        record.emit("request_complete_blocks_empty_still_attached", weight_backing_reusable=False)

    def observe():
        need = memory.snapshot(loop.now)["live_blocks"]
        decision = control.observe(memory.q, Observation(need, need), loop.now)
        if decision["restore_eligible"]:
            record.emit(
                "restore_eligible_observation",
                eligible_count=decision["restore_count"],
                target_q=memory.q - 1,
                threshold_blocks=0.7 * memory.capacity(memory.q - 1),
            )
        else:
            record.emit("restore_ineligible_observation", need_blocks=need)
        if decision["target"] is not None:
            require(executor.start(decision["target"], need, decision["reason"]), "Fixture staging")

    loop.schedule(10, 0, lambda: release("a"))
    loop.schedule(60, 0, lambda: release("b"))
    for at in (10, 20, 30, 40, 50, 60, 70, 80):
        loop.schedule(at, 2, observe)
    while loop.queue:
        loop.timestamp()
    commits = [
        e for e in record.events if e["event"] == "assignment_committed_old_backing_released"
    ]
    require([e["time_ms"] for e in commits] == [37.1, 87.1], "Fixture commit times")
    require([e["q"] for e in commits] == [1, 0], "Fixture reverse path")
    detachments = [
        e["detached_blocks"] for e in record.events if e["event"] == "empty_backing_detached"
    ]
    require(detachments == [35, 30], "Fixture detachment count")
    if expected is not None:
        # Compare every accepted event's time, occupancy, budget and reservation.
        keys = (
            "event",
            "time_ms",
            "q",
            "live_blocks",
            "empty_attached_blocks",
            "in_flight_D_bytes",
            "charged_bytes",
        )
        actual = [e for e in record.events if e["event"] in {r["event"] for r in expected}]
        require(len(actual) == len(expected), "Fixture event count")
        for a, b in zip(actual, expected):
            require(
                all(a[k] == b[k] for k in keys), f"Fixture differs: {a['event']} at {a['time_ms']}"
            )
    return record.events

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from recovery_serving.scheduler.joint_experiment import (
    build_workloads,
    mark_stable_recovery,
    run_suite,
)
from recovery_serving.scheduler.precision_adapter import ScheduledPrecisionReplay
from recovery_serving.scheduler.recovery_study import add_probes, choose_anchors, probe_requests
from recovery_serving.scheduler.space_metrics import restore_deficit
from reserve_sim.costs import dispatch
from reserve_sim.engine import SimulationConfig, Simulator
from reserve_sim.fixtures import FixtureCosts
from reserve_sim.memory import MemoryLedger
from reserve_sim.reporting import recovery_episodes


class TimingFixture:
    """Arbitrary operation timings and memory, solely for integration correctness."""

    def __init__(self):
        layouts = {}
        for name, high, drop, restore in (
            ("page_remapped", 128, 0, 64),
            ("reference_coexistence", 112, 32, 96),
        ):
            layouts[name] = {
                "W_bytes": [10_000 - 4 * (high + 16 * q) for q in range(29)],
                "D_drop_bytes": [0] + [drop] * 28,
                "D_restore_bytes": [0] + [restore] * 28,
            }
        self.spec = {
            "B_bytes": 10_000,
            "R_bytes": 0,
            "H_bytes": 0,
            "kv_block_bytes": 4,
            "scenarios": layouts,
            "layer_order": list(range(28)),
            "workload_limits": {
                "max_prompt_tokens": 1024,
                "max_new_tokens": 1024,
                "max_context_tokens": 2048,
                "batch_cap": 8,
            },
        }
        self.cost_rows = []
        for q in (0, 1, 28):
            for phase in ("prefill", "decode"):
                for batch in (1, 2, 4, 8):
                    for length in (256, 512, 1024, 2048):
                        duration = 15 + length / 32 + batch if phase == "prefill" else 2 + batch
                        self.cost_rows.append(
                            {
                                "case_id": f"fixture-{q}-{phase}-{batch}-{length}",
                                "q": q,
                                "phase": phase,
                                "batch": batch,
                                "length": length,
                                "AWQ_dispatch": dispatch(q, phase, batch, length),
                                "synchronized_host_operation_ms_median": duration,
                            }
                        )
        self.switch_rows = ()

    def manifest(self):
        return {"source": "synthetic fixture; no hardware timing measurements"}


def workload(requests, horizon=8000):
    return {
        "schema_version": 1,
        "horizon_ms": horizon,
        "analysis": {"burst_end_ms": 0},
        "requests": [
            {
                "request_id": rid,
                "arrival_ms": 0,
                "prompt_tokens": prompt,
                "max_new_tokens": cap,
                "replay_new_tokens": output,
                "deadline_ms": horizon,
            }
            for rid, prompt, cap, output in requests
        ],
    }


@patch("reserve_sim.engine.TransitionCosts", return_value=FixtureCosts())
class JointAdmissionTests(unittest.TestCase):
    def test_fcfs_reproduces_original_engine_events(self, _):
        artifacts = TimingFixture()
        trace = workload([(str(i), 512, 32, 9) for i in range(12)])
        config = SimulationConfig()
        expected = Simulator(artifacts, trace, config).run()
        actual = ScheduledPrecisionReplay(artifacts, trace, config, "fcfs", [(512, 9)]).run()
        self.assertEqual(actual.recorder.events, expected.recorder.events)
        self.assertEqual(actual.operations, expected.operations)
        self.assertGreater(max(e["q"] for e in actual.recorder.events), 0)
        self.assertEqual(actual.memory.q, 0)

    def test_space_admits_short_work_and_drain_has_a_queue_age_escape(self, _):
        trace = workload([("active", 1024, 128, 64), ("big", 1024, 128, 64), ("short", 256, 2, 1)])
        for variant, expected in (
            ("time-based", ["big"]),
            ("space-based", ["short"]),
            ("drain", []),
        ):
            with self.subTest(variant=variant):
                sim = ScheduledPrecisionReplay(
                    TimingFixture(), trace, SimulationConfig(), variant, [(1024, 64), (256, 1)]
                )
                sim.loop.timestamp()
                active = sim.states["active"]
                active.status, active.generated_tokens, active.cached_tokens = "active", 1, 1024
                sim.waiting.remove("active")
                sim.memory.q = 1
                sim.memory.allocate("active", 64, sim.loop.now)
                self.assertEqual([s.request.request_id for s in sim._prefill_candidate()], expected)
                self.assertEqual(
                    sim.recorder.events[-1]["restore_limit_blocks"],
                    89 if variant == "space-based" else None,
                )
                sim.loop.now = 100
                self.assertEqual([s.request.request_id for s in sim._prefill_candidate()], ["big"])

    def test_uncommitted_capacity_shortfall_is_visible_to_controller(self, _):
        trace = workload([(str(i), 1024, 128, 1) for i in range(4)])
        sim = ScheduledPrecisionReplay(
            TimingFixture(), trace, SimulationConfig(), "time-based", [(1024, 1)]
        )
        sim.loop.timestamp()
        candidate = sim._prefill_candidate()
        self.assertEqual(len(candidate), 4)
        observation = sim._observation(candidate, [])
        self.assertEqual(observation.need_blocks, 256)
        self.assertTrue(observation.idle_needs_drop)
        self.assertEqual(sim.memory.snapshot(sim.loop.now)["live_blocks"], 0)

    def test_frozen_proposals_depend_only_on_observed_state(self, _):
        def proposed(output):
            sim = ScheduledPrecisionReplay(
                TimingFixture(),
                workload([("a", 512, 32, output), ("b", 256, 32, 2)]),
                SimulationConfig(),
                "time-based",
                [(512, 12), (256, 2)],
            )
            sim.loop.timestamp()
            sim._prefill_candidate()
            return sim.recorder.events[-1]

        self.assertEqual(proposed(1), proposed(31))

    def test_suite_provenance_and_shared_workload(self, _):
        trace = workload([("a", 512, 32, 1), ("b", 256, 32, 2)])
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "joint"
            rows = run_suite(
                TimingFixture(),
                {"burst": trace},
                [(256, 2), (512, 1)],
                {},
                output,
                ["page_remapped"],
                ["fcfs", "space-based"],
            )
            self.assertEqual(
                {r["measurement_kind"] for r in rows}, {"synthetic_timing_correctness_fixture"}
            )
            self.assertTrue(all(r["completed"] == 2 and r["budget_ok"] for r in rows))
            meta = json.loads((output / "experiment.json").read_text())
            for variant in ("fcfs", "space-based"):
                m = json.loads(
                    (output / "burst" / "page_remapped" / variant / "manifest.json").read_text()
                )
                self.assertEqual(m["workload_content_sha256"], meta["workload_sha256"]["burst"])


class ExperimentalDesignTests(unittest.TestCase):
    def test_probe_freezes_first_qualifying_queue_clear_observation_per_level(self):
        memory = MemoryLedger(TimingFixture().spec, "page_remapped")

        def observation(time_ms, q, demand, oldest=0):
            return {
                "event": "controller_observation",
                "time_ms": time_ms,
                "q": q,
                "oldest_queue_wait_ms": oldest,
                "need_blocks": demand,
                "mandatory_need_blocks": demand,
                "next_restore_physically_feasible": True,
            }

        events = [
            observation(1, 1, 49),
            observation(2, 1, 49),
            observation(3, 1, 49),
            observation(4, 2, 52, oldest=101),
            observation(5, 2, 100),
            observation(6, 2, 52),
        ]
        anchors = choose_anchors(events, memory, 1, 0.7, 16, 64)
        self.assertEqual(
            [(a["name"], a["arrival_ms"]) for a in anchors], [("probe-q1", 2), ("probe-q2", 6)]
        )
        trace = workload([("small", 256, 32, 16), ("large", 1024, 128, 128)])
        extended = add_probes(trace, probe_requests(trace), anchors[0]["arrival_ms"])
        self.assertEqual(extended["analysis"], trace["analysis"])
        self.assertEqual(extended["requests"][:2], trace["requests"])
        self.assertEqual([r["arrival_ms"] for r in extended["requests"][2:]], [2, 2])
        self.assertEqual(
            [r["deadline_ms"] - r["arrival_ms"] for r in extended["requests"][2:]], [8000, 8000]
        )

    def test_space_deficit_uses_copy_capacity_and_stops_at_transfer(self):
        memory = MemoryLedger(TimingFixture().spec, "reference_coexistence")
        # At q=1 the steady target fits 112 blocks. The current weights plus the
        # copy reserve leave room for only 104 blocks.
        events = [
            {
                "event": "controller_observation",
                "time_ms": 4,
                "q": 1,
                "mandatory_need_blocks": 110,
                "pending_reader_blocks": 2,
            },
            {"event": "transition_requested", "time_ms": 8, "q": 1},
            {"event": "assignment_committed_old_backing_released", "time_ms": 12, "q": 0},
            {"event": "run_finished", "time_ms": 20, "q": 0},
        ]
        peak_blocks, block_seconds = restore_deficit(memory, events, burst_end_ms=6)
        self.assertEqual(peak_blocks, 8)
        self.assertAlmostEqual(block_seconds, 0.016)
        self.assertEqual(restore_deficit(memory, events, burst_end_ms=9), (None, None))

    def test_arrival_controls_keep_identical_heldout_requests_and_relative_deadlines(self):
        root = Path(__file__).resolve().parents[2]
        inputs = root / "data/burstgpt-scheduler-sample.csv"
        traces, calibration, provenance = build_workloads(inputs, 6, 20)
        self.assertEqual(len(calibration), 32)
        self.assertEqual(provenance["distinct_evaluation_requests"], 12)
        first, second = (traces[load]["requests"] for load in ("steady", "burst"))
        self.assertEqual(len(first), 72)
        self.assertEqual(traces["steady"]["horizon_ms"], traces["burst"]["horizon_ms"])
        for left, right in zip(first, second):
            for key in ("request_id", "prompt_tokens", "max_new_tokens", "replay_new_tokens"):
                self.assertEqual(left[key], right[key])
            self.assertEqual(left["deadline_ms"] - left["arrival_ms"], 20_000)
            self.assertEqual(right["deadline_ms"] - right["arrival_ms"], 20_000)
        self.assertEqual(traces["burst"]["analysis"]["burst_end_ms"], 274)

    def test_immediate_drop_invalidates_stable_recovery(self):
        def commit(t, previous, q):
            return {
                "event": "assignment_committed_old_backing_released",
                "time_ms": t,
                "previous_q": previous,
                "q": q,
            }

        events = [
            commit(10, 0, 1),
            commit(30, 1, 0),
            {"event": "destination_reserved_copy_started", "time_ms": 30, "q": 0, "target_q": 1},
            commit(35, 0, 1),
            commit(1600, 1, 0),
        ]
        sim = SimpleNamespace(
            recorder=SimpleNamespace(events=events),
            loop=SimpleNamespace(now=3000),
            operations=[{"started_ms": 1700, "q": 0}],
        )
        episodes = recovery_episodes(sim, 5)
        mark_stable_recovery(episodes, events)
        first, second = episodes
        self.assertFalse(first["stable_fp16_for_1s"])
        self.assertIsNone(first["first_subsequent_fp16_work_ms"])
        self.assertTrue(second["stable_fp16_for_1s"])
        self.assertEqual(second["first_subsequent_fp16_work_ms"], 1700)

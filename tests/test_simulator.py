import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from reserve_sim.artifacts import AcceptedArtifacts, text_bool
from reserve_sim.control import Controller, Observation
from reserve_sim.costs import OperationCosts, TransitionCosts, UnsupportedShape
from reserve_sim.engine import Request, SimulationConfig, Simulator
from reserve_sim.events import EventLoop, Recorder, TransitionExecutor
from reserve_sim.fixtures import FixtureCosts, fixture_spec, recovery_fixture
from reserve_sim.memory import MemoryLedger, block_count
from reserve_sim.reporting import request_rows, save_run, summarize
from reserve_sim.validation import compare_requests

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = Path(
    os.environ.get(
        "RESERVE_SIM_EVIDENCE",
        ROOT / "data/precision/capacity_validation_20261128T034846_062427Z.zip",
    )
).expanduser()
ARTIFACTS = (
    AcceptedArtifacts(EVIDENCE)
    if EVIDENCE.is_file() or "RESERVE_SIM_EVIDENCE" in os.environ
    else None
)
CALIBRATION_REQUIRED = "Accepted calibration ZIP unavailable; see docs/precision-simulator.md"


def workload(n=1, prompt=256, output=3, maximum=32, horizon=5000):
    return {
        "schema_version": 1,
        "horizon_ms": horizon,
        "requests": [
            {
                "request_id": f"r{i:03d}",
                "arrival_ms": 0,
                "prompt_tokens": prompt,
                "max_new_tokens": maximum,
                "replay_new_tokens": output,
                "deadline_ms": horizon,
            }
            for i in range(n)
        ],
    }


class PackageTests(unittest.TestCase):
    def test_cpu_import_and_cli_help_without_calibration(self):
        code = (
            "import sys; from reserve_sim.cli import main; "
            "from reserve_sim.engine import Simulator; "
            "assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules; "
            "sys.argv = ['reserve-sim', '--help']; main()"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--evidence", result.stdout)

    def test_missing_calibration_explains_setup(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.zip"
            result = subprocess.run(
                [sys.executable, "-m", "reserve_sim", "--evidence", str(missing), "audit"],
                capture_output=True,
                text=True,
            )
        self.assertEqual(result.returncode, 2)
        self.assertIn("RESERVE_SIM_EVIDENCE", result.stderr)


@unittest.skipUnless(ARTIFACTS is not None, CALIBRATION_REQUIRED)
class ArtifactTests(unittest.TestCase):
    def test_full_accepted_manifest(self):
        self.assertEqual(ARTIFACTS.integrity["verified_files"], 534)

    def test_reject_modified_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "changed.zip"
            path.write_bytes(ARTIFACTS.path.read_bytes() + b"changed")
            with self.assertRaisesRegex(ValueError, "frozen accepted"):
                AcceptedArtifacts(path)

    def test_directional_flags_are_explicit(self):
        self.assertFalse(text_bool("False"))
        self.assertTrue(text_bool("True"))
        with self.assertRaises(ValueError):
            text_bool("0")

    def test_fit_roles_and_capacity_arrays(self):
        self.assertEqual({int(r["q"]) for r in ARTIFACTS.cost_rows}, {0, 1, 7, 14, 21, 28})
        for scenario, expected in (
            ("page_remapped", [1690, 2614, 3539, 4464, 5389]),
            ("reference_coexistence", [1572, 2500, 3424, 4346, 5284]),
        ):
            m = MemoryLedger(ARTIFACTS.spec, scenario)
            self.assertEqual([m.capacity(q) for q in (0, 7, 14, 21, 28)], expected)

    def test_all_frozen_heldout_predictions_match(self):
        frozen = ARTIFACTS.json("frozen_predictions.json")["rows"]
        checked = 0
        for basis in ("host", "gpu"):
            costs = OperationCosts(ARTIFACTS.cost_rows, basis)
            for record in frozen:
                if record["metric"] != costs.metric:
                    continue
                shape = record["spec"]
                prediction = costs.duration(
                    shape["q"], shape["phase"], shape["batch"], shape["length"]
                )
                self.assertAlmostEqual(prediction, record["prediction_ms"], places=10)
                checked += 1
        self.assertEqual(checked, 112)

    def test_dispatch_boundary_and_extrapolation_rejected(self):
        costs = OperationCosts(ARTIFACTS.cost_rows)
        for shape in (
            (28, "prefill", 1, 1023),
            (28, "prefill", 3, 341),
            (0, "decode", 1, 2049),
            (14, "decode", 9, 1024),
        ):
            with self.assertRaises(UnsupportedShape):
                costs.duration(*shape)
        self.assertGreater(costs.duration(28, "decode", 8, 1023), 0)

    def test_transition_uses_one_coherent_nonwarmup_timing_trial(self):
        costs = TransitionCosts(ARTIFACTS.switch_rows)
        for layer in range(28):
            for direction in ("fp16_to_awq", "awq_to_fp16"):
                sample = costs.sample(layer, direction)
                original = costs.samples[layer, direction]
                self.assertEqual(original["phase"], "idle")
                self.assertEqual(original["warmup"], "False")
                self.assertEqual(
                    sample["duration_ms"], float(original["transition_after_prior_wait_host_ms"])
                )
                self.assertEqual(
                    sample["actual_copied_bytes"],
                    24320512 if direction == "fp16_to_awq" else 93595648,
                )


class MemoryTests(unittest.TestCase):
    def test_15_16_17_token_rounding(self):
        self.assertEqual([block_count(n) for n in (0, 15, 16, 17)], [0, 1, 1, 2])

    def test_exact_capacity_and_one_block_overflow(self):
        m = MemoryLedger(fixture_spec(), "fixture", 0)
        m.allocate("a", 100, 0)
        self.assertEqual(m.charged(), 400)
        with self.assertRaises(ValueError):
            m.allocate("a", 1, 0)

    def test_empty_attached_not_weight_backing_until_detached(self):
        m = MemoryLedger(fixture_spec(), "fixture", 2)
        m.allocate("a", 145, 0)
        charged = m.charged()
        m.release("a")
        self.assertEqual(m.charged(), charged)
        m.detach(list(m.blocks)[:35], 0)
        self.assertEqual(m.charged(), charged - 35)

    def test_reader_fence_prevents_reuse_and_detachment(self):
        m = MemoryLedger(fixture_spec(), "fixture", 0)
        m.allocate("a", 100, 0)
        m.readers("a", 5)
        m.release("a")
        self.assertEqual(m.snapshot(1)["pending_reader_blocks"], 100)
        self.assertFalse(m.can_allocate(1, 1))
        with self.assertRaisesRegex(ValueError, "live/pending"):
            m.detach([0], 1)
        m.allocate("b", 100, 5)
        self.assertEqual(m.next_block_id, 100)

    def test_smaller_target_can_still_lack_drop_staging(self):
        m = MemoryLedger(fixture_spec(), "fixture", 0)
        m.allocate("a", 90, 0)
        self.assertGreater(m.capacity(1), 90)
        self.assertFalse(m.transition_plan(1, 0)["feasible"])

    def test_live_blocks_cannot_be_detached(self):
        m = MemoryLedger(fixture_spec(), "fixture", 2)
        m.allocate("a", 1, 0)
        with self.assertRaises(ValueError):
            m.detach([0], 0)


class ControllerTests(unittest.TestCase):
    def test_arrivals_do_not_advance_persistence(self):
        c = Controller([100, 130, 160])
        for _ in range(10):
            c.observe(2, Observation(65, 65))
        self.assertEqual(c.restore_count, 0)
        c.observe(2, Observation(65, 65), 10)
        c.observe(2, Observation(65, 65), 10)
        self.assertEqual(c.restore_count, 1)

    def test_three_consecutive_eligible_observations(self):
        c = Controller([100, 130, 160])
        self.assertIsNone(c.observe(2, Observation(85, 85), 10)["target"])
        self.assertIsNone(c.observe(2, Observation(85, 85), 20)["target"])
        self.assertEqual(c.observe(2, Observation(85, 85), 30)["target"], 1)
        c.reset()
        self.assertFalse(c.observe(1, Observation(85, 85), 40)["restore_eligible"])

    def test_hard_safety_bypasses_persistence_and_chooses_smallest_target(self):
        c = Controller([100, 130, 160])
        result = c.observe(0, Observation(101, 101))
        self.assertEqual(result["target"], 1)
        self.assertEqual(result["reason"], "hard_drop")
        self.assertEqual(c.drop_count, 0)

    def test_oscillation_resets_eligible_count(self):
        c = Controller([100, 130, 160])
        for i, need in enumerate((65, 100, 65, 100, 65)):
            self.assertIsNone(c.observe(1, Observation(need, need), i)["target"])
        self.assertEqual(c.restore_count, 1)


class EventTests(unittest.TestCase):
    def test_same_timestamp_completions_then_arrivals_then_decision(self):
        loop, seen = EventLoop(), []
        loop.schedule(5, 1, lambda: seen.append("arrival"))
        loop.schedule(5, 0, lambda: seen.append("completion"))
        loop.schedule(5, 2, lambda: seen.append("observation"))
        loop.timestamp()
        self.assertEqual(seen, ["completion", "arrival", "observation"])

    @unittest.skipUnless(ARTIFACTS is not None, CALIBRATION_REQUIRED)
    def test_hand_fixture_matches_all_accepted_events(self):
        events = recovery_fixture(ARTIFACTS.json("hand_fixture_events.json"))
        self.assertEqual(events[-1]["time_ms"], 87.1)
        self.assertTrue(all(e["budget_ok"] for e in events))

    def executor(self, duration=5, reader=2):
        loop = EventLoop()
        memory = MemoryLedger(fixture_spec(), "fixture", 2)
        memory.allocate("a", 85, 0)
        recorder = Recorder(loop, memory)
        executor = TransitionExecutor(
            loop, memory, recorder, [0, 1], FixtureCosts(duration), lambda _: None, reader, 0.1, 0
        )
        self.assertTrue(executor.start(1, 85, "fixture"))
        return loop, memory, recorder, executor

    def test_compute_before_readiness_rejected(self):
        _, _, _, executor = self.executor()
        with self.assertRaisesRegex(ValueError, "before transition readiness"):
            executor.require_compute_ready()

    def test_cancel_restore_before_copy_releases_reservation(self):
        loop, memory, _, executor = self.executor()
        loop.schedule(2, 2, lambda: self.assertTrue(executor.cancel_for_mandatory_pressure(140)))
        while loop.queue:
            loop.timestamp()
        self.assertEqual(memory.q, 2)
        self.assertEqual(memory.D, 0)
        self.assertIsNone(executor.active)
        self.assertEqual(len(executor.copy_intervals), 0)

    def test_copy_started_must_finish_atomically(self):
        loop, memory, record, executor = self.executor()
        loop.schedule(3, 1, lambda: self.assertFalse(executor.cancel_for_mandatory_pressure(140)))
        while loop.queue:
            loop.timestamp()
        self.assertEqual(memory.q, 1)
        self.assertTrue(any(e["event"] == "restore_atomic_finish_required" for e in record.events))
        self.assertEqual(memory.D, 0)

    def test_zero_duration_diagnostic_still_commits_after_readiness(self):
        loop, memory, record, _ = self.executor(0, 0)
        while loop.queue:
            loop.timestamp()
        self.assertEqual(memory.q, 1)
        self.assertEqual(record.events[-1]["time_ms"], 0)


@unittest.skipUnless(ARTIFACTS is not None, CALIBRATION_REQUIRED)
class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pressure_workload = json.loads(
            (ROOT / "data/precision/traces/pressure_recovery.json").read_text()
        )
        cls.pressure = {
            scenario: Simulator(
                ARTIFACTS, cls.pressure_workload, SimulationConfig(scenario=scenario)
            ).run()
            for scenario in ("page_remapped", "reference_coexistence")
        }

    def test_first_token_is_prefill_no_extra_decode(self):
        sim = Simulator(ARTIFACTS, workload(n=4, output=1)).run()
        self.assertEqual(len(sim.operations), 1)
        duration = OperationCosts(ARTIFACTS.cost_rows).duration(0, "prefill", 4, 256)
        for row in request_rows(sim):
            self.assertEqual(row["ttft_ms"], duration)
            self.assertEqual(row["e2e_ms"], duration)
            self.assertEqual(row["cached_tokens"], 256)

    def test_controller_growth_uses_next_execution_batch(self):
        sim = Simulator(ARTIFACTS, workload(n=9))
        for req_id, state in sim.states.items():
            state.status = "active"
            state.cached_tokens = 256
            state.generated_tokens = 1
            sim.memory.allocate(req_id, 16, 0)
        self.assertEqual(len(sim._decode_candidate()), 8)
        self.assertEqual(sim._mandatory_need(), 9 * 16 + 8)

    def test_decode_charges_whole_batch_once(self):
        sim = Simulator(ARTIFACTS, workload(n=4, output=3)).run()
        self.assertEqual(len(sim.operations), 3)
        for state in sim.states.values():
            self.assertAlmostEqual(
                state.completed_ms, sum(o["duration_ms"] for o in sim.operations)
            )
            self.assertEqual(state.cached_tokens, 258)

    def test_no_pressure_no_switch(self):
        sim = Simulator(ARTIFACTS, workload()).run()
        summary = summarize(sim)
        self.assertEqual(summary["transitions"], 0)
        self.assertEqual(summary["recovery_outcome"], "no_drop")

    def test_request_pressure_and_recovery_both_memory_layouts(self):
        for scenario, sim in self.pressure.items():
            with self.subTest(scenario=scenario):
                summary = summarize(sim)
                self.assertEqual(summary["completed_requests"], 40)
                self.assertEqual(summary["generated_tokens"], 2600)
                self.assertEqual(summary["final_q"], 0)
                self.assertEqual(summary["max_resident_requests"], 40)
                self.assertGreater(summary["max_live_blocks"], sim.memory.capacity(0))
                self.assertTrue(summary["all_logged_budgets_ok"])
                self.assertGreater(summary["transitions"], 0)
                self.assertTrue(summary["recovery_episodes"][0]["stable_fp16_for_1s"])

    def test_incremental_prefix_path_and_reverse_restoration(self):
        for sim in self.pressure.values():
            commits = [
                e
                for e in sim.recorder.events
                if e["event"] == "assignment_committed_old_backing_released"
            ]
            for e in commits:
                self.assertEqual(abs(e["q"] - e["previous_q"]), 1)
                self.assertEqual(
                    e["layer"], ARTIFACTS.spec["layer_order"][max(e["q"], e["previous_q"]) - 1]
                )
            drop_layers = [e["layer"] for e in commits if e["q"] > e["previous_q"]]
            restore_layers = [e["layer"] for e in commits if e["q"] < e["previous_q"]]
            self.assertEqual(restore_layers, list(reversed(drop_layers)))

    def test_tokens_positions_and_requests_counted_once_through_switches(self):
        for sim in self.pressure.values():
            completed = [
                e["request_id"] for e in sim.recorder.events if e["event"] == "request_completed"
            ]
            self.assertEqual(len(completed), len(set(completed)))
            for e in sim.recorder.events:
                if e["event"] == "token_ready":
                    self.assertEqual(e["cached_tokens"], 1024 + e["generated_tokens"] - 1)
            self.assertTrue(all(len(s.token_q) == 65 for s in sim.states.values()))

    def test_serial_compute_copy_timelines_and_batch_cap(self):
        for sim in self.pressure.values():
            self.assertTrue(all(o["batch"] <= 8 for o in sim.operations))
            for a, b in sim.compute_intervals:
                for c, d in sim.executor.copy_intervals:
                    self.assertTrue(b <= c or d <= a)
            for (_, b), (c, _) in zip(sim.compute_intervals, sim.compute_intervals[1:]):
                self.assertLessEqual(b, c)

    def test_identical_replay_produces_identical_events(self):
        first = self.pressure["page_remapped"]
        second = Simulator(ARTIFACTS, self.pressure_workload).run()
        self.assertEqual(first.recorder.events, second.recorder.events)

    def test_arrival_during_transition_queues_without_mutating_active_tokens(self):
        base = self.pressure["page_remapped"]
        at = (
            next(
                e["time_ms"]
                for e in base.recorder.events
                if e["event"] == "destination_reserved_copy_started"
            )
            + 1
        )
        w = copy.deepcopy(self.pressure_workload)
        w["requests"].append(
            {
                "request_id": "late",
                "arrival_ms": at,
                "prompt_tokens": 1024,
                "max_new_tokens": 1024,
                "replay_new_tokens": 3,
            }
        )
        sim = Simulator(ARTIFACTS, w).run()
        event = next(
            e
            for e in sim.recorder.events
            if e["event"] == "request_arrived" and e["request_id"] == "late"
        )
        self.assertTrue(event["transition_in_flight"])
        self.assertGreaterEqual(sim.states["late"].admitted_ms, at)
        self.assertEqual(sim.states["late"].generated_tokens, 3)

    def test_unsupported_and_censored_stay_in_slo_denominator(self):
        w = workload(n=2, horizon=20)
        w["requests"][1]["prompt_tokens"] = 1
        sim = Simulator(ARTIFACTS, w).run()
        summary = summarize(sim)
        self.assertEqual(summary["unsupported_requests"], 1)
        self.assertEqual(summary["unfinished_requests"], 1)
        self.assertEqual(summary["slo_denominator_arrived_requests_with_declared_slo"], 2)
        self.assertEqual(summary["slo_attainment"], 0)
        self.assertIsNone(summary["p95_e2e_ms_completed_only"])

    def test_static_lifetime_guards_and_low_capacity_queueing(self):
        for mode in ("static_fp16", "static_awq"):
            sim = Simulator(
                ARTIFACTS, workload(n=64, output=1, maximum=1024), SimulationConfig(mode=mode)
            ).run()
            self.assertTrue(all(e["budget_ok"] for e in sim.recorder.events))
            self.assertEqual(summarize(sim)["transitions"], 0)
            self.assertEqual(summarize(sim)["completed_requests"], 64)

    def test_empty_trace_metrics_are_explicit(self):
        sim = Simulator(ARTIFACTS, workload(n=0)).run()
        summary = summarize(sim)
        self.assertEqual(summary["generated_tokens"], 0)
        self.assertIsNone(summary["p95_ttft_ms_observed_first_tokens"])
        self.assertIsNone(summary["slo_attainment"])

    def test_max_context_never_issues_extra_boundary_decode(self):
        sim = Simulator(
            ARTIFACTS, workload(prompt=1024, maximum=1024, output=1024, horizon=120000)
        ).run()
        self.assertEqual(sim.states["r000"].cached_tokens, 2047)
        self.assertEqual(max(o["length"] for o in sim.operations if o["phase"] == "decode"), 2046)

    def test_future_outcomes_are_absent_from_policy_requests(self):
        self.assertNotIn("replay_new_tokens", Request.__dataclass_fields__)
        self.assertNotIn("burst_end_ms", Observation.__dataclass_fields__)
        short = Simulator(ARTIFACTS, workload(output=1)).run()
        long = Simulator(ARTIFACTS, workload(output=8)).run()
        self.assertEqual(short.operations[0], long.operations[0])

    def test_save_run_refuses_to_overwrite_evidence(self):
        w = workload()
        sim = Simulator(ARTIFACTS, w).run()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run"
            save_run(sim, path, w)
            self.assertTrue((path / "manifest.json").exists())
            with self.assertRaises(FileExistsError):
                save_run(sim, path, w)


class ValidationTests(unittest.TestCase):
    def test_latency_gate_distinguishes_pass_and_fail(self):
        observed = {"a": {"status": "completed", "ttft_ms": 100, "e2e_ms": 200}}
        predicted = {"a": {"status": "completed", "ttft_ms": 105, "e2e_ms": 210}}
        self.assertEqual(compare_requests(predicted, observed)["latency_gate_status"], "PASS")
        predicted["a"]["ttft_ms"] = 200
        self.assertEqual(compare_requests(predicted, observed)["latency_gate_status"], "FAIL")

    def test_unfinished_validation_never_silently_passes(self):
        predicted = {"a": {"status": "active", "ttft_ms": 100, "e2e_ms": None}}
        observed = {"a": {"status": "completed", "ttft_ms": 100, "e2e_ms": 200}}
        self.assertEqual(compare_requests(predicted, observed)["latency_gate_status"], "INCOMPLETE")

    def test_missing_validation_requests_are_rejected(self):
        with self.assertRaises(ValueError):
            compare_requests({"a": {}}, {})


if __name__ == "__main__":
    unittest.main()

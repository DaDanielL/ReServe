import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from recovery_serving.config import load_config
from recovery_serving.experiment import prepare
from recovery_serving.experiments.live_suite import PRESETS, run_live
from recovery_serving.live import execute, parser, supplied_budgets, validate
from recovery_serving.live_benchmark import run_policy
from recovery_serving.live_data import Encoded, Profile, Prompt, arrival_trace, split_prompts
from recovery_serving.precision import PrecisionMode
from recovery_serving.prediction_data import export_prediction_data
from recovery_serving.scheduler.runner import live_runs, write_live_csv
from recovery_serving.scheduling import SCHEDULER_POLICIES, LengthPredictor, OnlineRequest

ROOT = Path(__file__).resolve().parents[2]


def row(text, i, length=2):
    return Prompt(str(i), text, None, (length,), 1.25)


class DeadlinesAndData(unittest.TestCase):
    def test_grouped_disjoint_split(self):
        prompts = [
            row("one plus two", 1),
            row("one   plus two", 2),
            row("x", 3),
            row("an overlong prompt", 4),
            row("ok", 5),
        ]
        cal, test = split_prompts(prompts, lambda s: [0] * len(s), 1, 2, 12, 99)
        self.assertEqual(len({p.group for p in cal + test}), 3)
        self.assertTrue(all(len(p.tokens) <= 12 for p in cal + test))

    def test_only_calibration_determines_device_target(self):
        observations = [
            {"input_tokens": 3, "generated_tokens": n, "ttft_s": 1.0, "tpot_s": 0.2}
            for n in (2, 3, 4, 5, 6)
        ]
        prof = Profile(observations)
        p = Encoded(row("hello", 3), [1, 2, 3], "g")
        d, length = prof.assign(p, 10.0, "device-p95")
        self.assertEqual(length, 5)
        self.assertAlmostEqual(d, 11.8)
        hidden = replace(
            p, source=replace(p.source, reference_outputs=(1000,), artifact_budget_s=100)
        )
        self.assertEqual(prof.assign(hidden, 10.0, "device-p95"), (d, length))
        self.assertEqual(prof.assign(p, 10.0, "artifact")[0], 11.25)
        self.assertEqual(prof.assign(p, 10.0, "jitserve-20s")[0], 30.0)

    def test_one_token_cohort_uses_measured_decode_only_for_extrapolation(self):
        obs = [{"input_tokens": 2, "generated_tokens": 1, "ttft_s": 0.25, "tpot_s": None}]
        prof = Profile(obs, decode_probe_s=0.05)
        request = OnlineRequest("test", 0, 1, 2)
        self.assertEqual(prof.service(request, 1), 0.25)
        self.assertAlmostEqual(prof.service(request, 3), 0.35)
        self.assertEqual(prof.decode_step_s, 0.05)

    def test_jitserve_only_budgets_and_input_validation(self):
        a = parser().parse_args(
            ["--source", "qwen-math", "--deadline-mode", "artifact", "--output", "test"]
        )
        with self.assertRaisesRegex(ValueError, "Only JITServe"):
            validate(a)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "budgets.csv"
            path.write_text("source_id,prompt_group,budget_s\na,h,0.5\n")
            self.assertEqual(supplied_budgets(path), {("a", "h"): 0.5})
            path.write_text("source_id,prompt_group,budget_s\na,h,nan\n")
            with self.assertRaises(ValueError):
                supplied_budgets(path)

    def test_real_trace_gaps_failures_and_replay_deadlines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(
                    ["Timestamp", "Model", "Request tokens", "Response tokens", "Log Type"]
                )
                for t, p, n in [
                    (1, 3, 2),
                    (2, 3, 6),
                    (3, 3, 0),
                    (10, 3, 1),
                    (10, 3, 99),
                    (20, 3, 1),
                ]:
                    writer.writerow([t, "ChatGPT", p, n, "Conversation log"])
            with patch("recovery_serving.live_data.source_file", return_value=path):
                trace = arrival_trace(Path(tmp), 3, 3, 0.5)
            self.assertEqual([r["arrival_s"] for r in trace], [0.0, 0.0, 5.0])
            cfg = load_config(ROOT / "configs/scheduler-burstgpt.yaml")
            w = cfg["workload"]
            w["path"] = str(path)
            w["burstgpt"].update(
                calibration_window_s=[0, 4], evaluation_window_s=[10, 21], time_scale=1.0
            )
            requests, _, _, _, _ = prepare(cfg)
            self.assertEqual(
                [round(r.deadline_s - r.arrival_s, 5) for r in requests], [0.75, 0.75, 0.75]
            )

            cfg["replay"]["max_new_tokens"] = 3
            requests, *_ = prepare(cfg)
            for request in requests:
                self.assertAlmostEqual(request.deadline_s - request.arrival_s, 0.45)


class ToyEngine:
    device = SimpleNamespace(type="cpu")
    eos = {9}
    kv_bytes_per_token = 1
    layer_names = ["first", "second"]
    layer_savings = [32, 32]
    saved_bytes = 64

    def set_level(self, target):
        self.level = target
        self.mode = PrecisionMode.LOW if target else PrecisionMode.HIGH

    def set_mode(self, mode):
        self.set_level(0 if PrecisionMode(mode) == PrecisionMode.HIGH else len(self.layer_names))

    def device_memory(self):
        return {}

    def step(self, token_lists, caches):
        # One prompt finishes at the first forward. The other hits the output cap.
        return [9 if ids[0] == 1 else 5 for ids in token_lists], [True] * len(caches)


class LiveExecution(unittest.TestCase):
    def test_joint_cuda_suite_reuses_measured_calibration_across_loads(self):
        engine = ToyEngine()
        engine.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=512))
        engine.encode = lambda text: [1] if int(text) % 2 else [2, 2]
        engine.describe = lambda: {
            "device": "cuda:0",
            "device_name": "unit-test fixture",
            "model": "fixture",
            "revision": "fixture",
            "cuda_runtime": "fixture",
        }
        prompts = [row(str(i), i) for i in range(10)]
        quick = replace(PRESETS["quick"], steady_gap_s=0.001)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                sys.modules,
                {"recovery_serving.live_model": SimpleNamespace(QwenEngine=lambda *_: engine)},
            ),
            patch.dict(PRESETS, {"quick": quick}),
            patch("recovery_serving.live.load_prompts", return_value=prompts) as load,
            patch("recovery_serving.experiments.live_report.write_live_plots"),
        ):
            out = Path(tmp)
            run_live(ROOT, out, out / "data", None, "quick", None)
            load.assert_called_once()
            steady, burst = (out / name for name in ("steady", "burst"))
            self.assertEqual(
                (steady / "calibration-high.json").read_bytes(),
                (burst / "calibration-high.json").read_bytes(),
            )
            workloads = [
                json.loads((case / "workload.json").read_text()) for case in (steady, burst)
            ]
            self.assertEqual(
                [r["source_id"] for r in workloads[0]], [r["source_id"] for r in workloads[1]]
            )
            self.assertNotEqual(
                [r["arrival_s"] for r in workloads[0]], [r["arrival_s"] for r in workloads[1]]
            )
            self.assertTrue(all(abs(r["budget_s"] - 20) < 1e-9 for w in workloads for r in w))
            with (out / "comparison.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 16)
            self.assertEqual(
                {r["policy"] for r in rows},
                {*SCHEDULER_POLICIES, "fixed_high", "fixed_low", "pressure"},
            )
            self.assertTrue(all(int(r["peak_live_kv_tokens"]) > 0 for r in rows))
            for case in (steady, burst):
                self.assertTrue((case / "prediction-results.csv").is_file())

    def test_current_and_historical_policy_names_in_commands_and_reports(self):
        for time_name, space_name in (("time-based", "space-based"), ("cost", "recovery")):
            with self.subTest(time=time_name), tempfile.TemporaryDirectory() as tmp:
                args = parser().parse_args(["--output", tmp, "--variants", time_name, space_name])
                validate(args)
                self.assertEqual(args.variants, ["time-based", "space-based"])
                folder = Path(tmp)
                stats = {f"rep-02-{name}": {"requests": 24} for name in (time_name, space_name)}
                (folder / "summary.json").write_text(json.dumps(stats))
                indexed = live_runs(folder)
                for name, saved in zip(args.variants, stats):
                    self.assertEqual(indexed[2, name], (folder / saved, stats[saved]))

    def test_live_baselines_and_separate_admission_wait(self):
        prompts = [Encoded(row("long", 3), [2] * 4, "l"), Encoded(row("short", 2), [1], "s")]
        online = [OnlineRequest(p.source.source_id, 0, 10, len(p.tokens)) for p in prompts]
        profile = Profile(
            [
                {"input_tokens": n, "generated_tokens": n, "ttft_s": 0.2, "tpot_s": 0.01}
                for n in (1, 4)
            ]
        )
        opts = parser().parse_args(
            [
                "--output",
                "unused",
                "--batch-size",
                "1",
                "--max-new-tokens",
                "3",
                "--variants",
                "first-come-first-served",
                "length-based",
            ]
        )
        validate(opts)
        for policy, first in zip(opts.variants, ("3", "2")):
            events = []
            rows, summary = run_policy(
                ToyEngine(),
                prompts,
                online,
                {"high": profile},
                "high",
                policy,
                opts,
                [],
                events.append,
            )
            self.assertEqual(
                next(
                    e["admitted"][0]
                    for e in events
                    if e["event"] == "admission_decision" and e["admitted"]
                ),
                first,
            )
            for row_data in rows:
                self.assertLessEqual(row_data["admitted_s"], row_data["started_s"])
                self.assertAlmostEqual(
                    row_data["queue_s"], row_data["admission_wait_s"] + row_data["dispatch_wait_s"]
                )
            self.assertGreaterEqual(summary["p95_admission_wait_s"], 0)
            self.assertGreaterEqual(summary["p95_dispatch_wait_s"], 0)

    def test_quick_live_pipeline_keeps_same_six_prompts_and_writes_csv(self):
        # Exercise ingestion, all five admission paths and reporting without a GPU.
        import contextlib
        import io

        engine = ToyEngine()
        engine.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=512))
        engine.encode = lambda text: [1] if int(text) % 2 else [2, 2]
        engine.describe = lambda: {"device": "cpu", "test_double": True}
        rows = [row(str(i), i) for i in range(10)]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            args = parser().parse_args(
                [
                    "--output",
                    tmp,
                    "--calibration",
                    "4",
                    "--requests",
                    "6",
                    "--max-new-tokens",
                    "3",
                    "--arrival-scale",
                    "0.000001",
                    "--burst-start",
                    "126000",
                    "--arrival-trace",
                    str(ROOT / "data/burstgpt-scheduler-sample.csv"),
                    "--variants",
                    *SCHEDULER_POLICIES,
                ]
            )
            validate(args)
            with (
                patch("recovery_serving.live.load_prompts", return_value=rows),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                execute(args, out, engine)
            manifest = json.loads((out / "workload.json").read_text())
            calibration = json.loads((out / "calibration-inputs.json").read_text())
            ids = [r["source_id"] for r in manifest]
            self.assertEqual(len(set(ids)), 6)
            self.assertTrue(set(ids).isdisjoint(r["source_id"] for r in calibration))
            self.assertEqual(manifest[0]["csv_line"], 3943)
            with write_live_csv(out).open() as stream:
                reported = list(csv.DictReader(stream))
            self.assertEqual({r["policy"] for r in reported}, set(SCHEDULER_POLICIES))
            self.assertTrue(all(r["device"] == "cpu" for r in reported))
            for (_, policy), (folder, stats) in live_runs(out).items():
                with self.subTest(policy=policy):
                    self.assertEqual(
                        [
                            r["source_id"]
                            for r in json.loads((folder / "requests.json").read_text())
                        ],
                        ids,
                    )
                    self.assertEqual(stats["requests"], 6)

            # This fixture checks the data joins and censorship without running a model.
            with self.assertRaisesRegex(ValueError, "CUDA"):
                export_prediction_data(out)
            run_path = out / "run.json"
            meta = json.loads(run_path.read_text())
            meta["hardware"] = {
                "device": "cuda:0",
                "device_name": "unit-test fixture",
                "model": "fixture",
                "revision": "fixture",
                "cuda_runtime": "fixture",
            }
            run_path.write_text(json.dumps(meta))
            request_path = out / "rep-01-fcfs" / "requests.json"
            request_path.write_text(json.dumps(json.loads(request_path.read_text())[::-1]))
            self.assertEqual(
                export_prediction_data(out),
                {"predictor-calibration.csv": 4, "prediction-results.csv": 30},
            )
            with (out / "predictor-calibration.csv").open() as f:
                history = list(csv.DictReader(f))
            predictor = LengthPredictor(
                (int(r["qwen_input_tokens"]), int(r["observed_output_tokens"])) for r in history
            )
            with (out / "prediction-results.csv").open() as f:
                predictions = list(csv.DictReader(f))
            self.assertTrue({r["source_id"] for r in history}.isdisjoint(ids))
            self.assertEqual({r["stop_reason"] for r in predictions}, {"eos", "length_cap"})
            for r in predictions:
                online = OnlineRequest(r["source_id"], 0, 0, int(r["qwen_input_tokens"]))
                self.assertEqual(int(r["predicted_output_tokens"]), predictor.remaining(online))
                obs = int(r["observed_output_tokens"])
                expected = str(abs(predictor.remaining(online) - obs))
                self.assertEqual(
                    r["natural_absolute_error_tokens"],
                    expected if r["stop_reason"] == "eos" else "",
                )
            calibration[0]["prompt_group"] = manifest[0]["prompt_group"]
            (out / "calibration-inputs.json").write_text(json.dumps(calibration))
            with self.assertRaisesRegex(ValueError, "overlap"):
                export_prediction_data(out)

    def test_wall_clock_scoring_counts_capped_requests_and_recovery(self):
        prompts = [Encoded(row("a", 1), [1], "x"), Encoded(row("b", 2), [2], "y")]
        online = [OnlineRequest(p.source.source_id, 0.0, 10.0, 1) for p in prompts]
        prof = Profile([{"input_tokens": 1, "generated_tokens": 2, "ttft_s": 0.1, "tpot_s": 0.1}])
        a = parser().parse_args(
            ["--output", "dummy", "--down-queue", "2", "--up-queue", "0", "--max-new-tokens", "3"]
        )
        events = []
        rows, summary = run_policy(
            ToyEngine(),
            prompts,
            online,
            {"low": prof, "high": prof},
            "dynamic",
            "space-based",
            a,
            [(0, 0.1)],
            events.append,
        )
        self.assertEqual([r["status"] for r in rows], ["eos", "length_cap"])
        self.assertEqual(summary["deadline_met"], 1)
        self.assertEqual(summary["deadline_attainment"], 0.5)
        self.assertEqual(summary["deadline_goodput_rps"], 0.1)
        self.assertEqual(
            [e["target_q"] for e in events if e["event"] == "layer_committed"], [1, 2, 1, 0]
        )
        self.assertEqual(
            [e["capacity_blocks"] for e in events if e["event"] == "layer_committed"],
            [a.high_kv_tokens // 16 + n for n in (2, 4, 2, 0)],
        )
        self.assertEqual(sum(e["event"] == "high_ready" for e in events), 1)
        self.assertIn([2], [e.get("forward_batches") for e in events])


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
    "install the live extra for weight and KV tests",
)
class ModelExecution(unittest.TestCase):
    def test_mixed_mode_cache_and_grouped_decode_match_independent_forwards(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM

        from recovery_serving.live_model import QwenEngine, SwitchableLinear

        torch.manual_seed(7)
        engine = object.__new__(QwenEngine)
        engine.device = torch.device("cpu")
        cfg = Qwen2Config(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        engine.model = Qwen2ForCausalLM(cfg).eval()
        layer = engine.model.model.layers[0].mlp
        original = layer.gate_proj.weight.detach().clone()
        layer.gate_proj = SwitchableLinear(layer.gate_proj)
        other = engine.model.model.layers[1].mlp
        other.gate_proj = SwitchableLinear(other.gate_proj)
        engine.groups = [[layer.gate_proj], [other.gate_proj]]
        engine.level = 0
        a, b = [1, 3, 5], [1, 7, 2]
        initial, caches = engine.step([a, b], [None, None])
        solo = [engine.step([p], [None]) for p in (a, b)]
        self.assertEqual(initial, [s[0][0] for s in solo])
        engine.set_mode("low")
        engine.set_level(1)
        self.assertIsNotNone(other.gate_proj.high)
        both, caches = engine.step([[v] for v in initial], caches)
        separate = [engine.step([[s[0][0]]], s[1]) for s in solo]
        self.assertEqual(both, [s[0][0] for s in separate])
        self.assertIsNone(layer.gate_proj.high)
        engine.set_mode("high")
        self.assertTrue(torch.equal(layer.gate_proj.high, original))
        after, _ = engine.step([[v] for v in both], caches)
        self.assertEqual(after, [engine.step([[s[0][0]]], s[1])[0][0] for s in separate])

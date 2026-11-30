import contextlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from experiments.cli import main

ROOT = Path(__file__).resolve().parents[2]


class StudyCLI(unittest.TestCase):
    def test_kaggle_plan_selects_native_cuda_without_starting_any_jobs(self):
        with (
            contextlib.redirect_stdout(io.StringIO()) as output,
            patch("experiments.cli.cuda_available") as cuda,
            patch("experiments.cli.subprocess.run") as launch,
        ):
            main(
                [
                    "--repo",
                    str(ROOT),
                    "--platform",
                    "kaggle",
                    "--no-simulator",
                    "--install",
                    "--plan",
                ]
            )
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["backend"], "cuda")
        self.assertEqual(plan["settings"]["device"], "cuda:0")
        self.assertEqual(plan["settings"]["requests"], 12)
        self.assertEqual(Path(plan["archive"]).parent.as_posix(), "/kaggle/working")
        launch.assert_not_called()
        cuda.assert_not_called()

    def test_cuda_refuses_to_start_without_a_device(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch("experiments.cli.cuda_available", side_effect=SystemExit(2)),
        ):
            output = Path(temp) / "study"
            for flag in ("--no-simulator", "--both"):
                with self.subTest(flag=flag), self.assertRaises(SystemExit):
                    main(["--repo", str(ROOT), flag, "--out", str(output)])
                self.assertFalse(output.exists())

    def test_combined_run_keeps_outputs_and_archives_separate(self):
        order = []

        def simulate(repo, output, evidence, preset):
            order.append("simulator")
            self.assertEqual(evidence, ROOT / "data/precision/accepted.zip")
            (output / "simulated.csv").write_text("simulated\n", encoding="utf-8")

        def measure(repo, output, data_dir, model_dir, preset, repeats):
            order.append("cuda")
            self.assertEqual(repeats, 2)
            (output / "measured.csv").write_text("measured\n", encoding="utf-8")

        def report(output, simulator):
            (output / "report.md").write_text(output.name, encoding="utf-8")

        with (
            tempfile.TemporaryDirectory() as temp,
            patch("experiments.cli.preflight"),
            patch("experiments.simulator_suite.run_simulator", side_effect=simulate),
            patch("experiments.live_suite.run_live", side_effect=measure),
            patch("experiments.report.write_report", side_effect=report),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            output = Path(temp) / "study"
            main(
                [
                    "--repo",
                    str(ROOT),
                    "--both",
                    "--evidence",
                    "data/precision/accepted.zip",
                    "--repeats",
                    "2",
                    "--archive",
                    "--out",
                    str(output),
                ]
            )
            self.assertEqual(order, ["simulator", "cuda"])
            for backend, name, kind in (
                ("simulator", "simulated.csv", "profile_backed_cpu_simulation"),
                ("cuda", "measured.csv", "wall_clock_model_inference"),
            ):
                with self.subTest(backend=backend):
                    folder = output / backend
                    manifest = json.loads((folder / "experiment-run.json").read_text())
                    self.assertEqual(manifest["backend"], backend)
                    self.assertEqual(manifest["measurement_kind"], kind)
                    self.assertEqual((folder / "report.md").read_text(), backend)
                    self.assertTrue((folder / name).is_file())
                    with zipfile.ZipFile(output / f"{backend}.zip") as bundle:
                        self.assertIn(f"{backend}/{name}", bundle.namelist())
                        self.assertTrue(all(n.startswith(f"{backend}/") for n in bundle.namelist()))

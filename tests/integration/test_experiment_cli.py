import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from recovery_serving.experiments.cli import main

ROOT = Path(__file__).resolve().parents[2]


class StudyCLI(unittest.TestCase):
    def test_kaggle_plan_selects_native_cuda_without_starting_any_jobs(self):
        with (
            contextlib.redirect_stdout(io.StringIO()) as output,
            patch("recovery_serving.experiments.cli.cuda_available") as cuda,
            patch("recovery_serving.experiments.cli.subprocess.run") as launch,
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
            patch("recovery_serving.experiments.cli.cuda_available", side_effect=SystemExit(2)),
        ):
            output = Path(temp) / "study"
            with self.assertRaises(SystemExit):
                main(["--repo", str(ROOT), "--no-simulator", "--out", str(output)])
            self.assertFalse(output.exists())

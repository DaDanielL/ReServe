"""Export the training observations and held-out predictions from a completed CUDA run."""

import argparse
import csv
import json
import tempfile
from pathlib import Path

from .live_data import digest
from .scheduling import canonical_policy


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def index_prompts(rows):
    indexed = {row["prompt_group"]: row for row in rows}
    if len(indexed) != len(rows) or len({row["source_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate prompt group or source ID within a split")
    return indexed


def observations(rows, prompts, cap):
    by_group = index_prompts(rows)
    if by_group.keys() != prompts.keys():
        raise ValueError("Observed requests differ from the saved prompt split")
    for group, prompt in prompts.items():
        row = by_group[group]
        n = row["generated_tokens"]
        if (
            row["source_id"] != prompt["source_id"]
            or row["input_tokens"] != prompt["qwen_input_tokens"]
        ):
            raise ValueError(f"Request identity or input length differs for {group}")
        if not 0 < n <= cap or n != len(row["token_ids"]):
            raise ValueError(f"Invalid observed output length for {group}")
        if row["status"] not in ("eos", "length_cap") or (
            row["status"] == "length_cap" and n != cap
        ):
            raise ValueError(f"Invalid stopping condition for {group}")
        yield (
            prompt,
            {
                "source_id": row["source_id"],
                "prompt_group": group,
                "qwen_input_tokens": row["input_tokens"],
                "observed_output_tokens": n,
                "stop_reason": row["status"],
                "ttft_s": row["ttft_s"],
                "tpot_s": row["tpot_s"],
                "e2e_s": row["e2e_s"],
            },
        )


def export_prediction_data(folder):
    folder = Path(folder)
    run = read_json(folder / "run.json")
    hardware = run.get("hardware", {})
    if run.get("measurement_kind") != "wall_clock_model_inference" or (
        hardware.get("device", "").split(":")[0] != "cuda"
    ):
        raise ValueError("Prediction export requires a recorded CUDA wall-clock inference run.")
    settings = run["settings"]
    cap = settings["max_new_tokens"]
    provenance = {
        "model": hardware["model"],
        "model_revision": hardware["revision"],
        "device": hardware["device"],
        "device_name": hardware["device_name"],
        "cuda_runtime": hardware["cuda_runtime"],
        "prompt_source": settings["source"],
        "output_cap_tokens": cap,
    }
    workload_path = folder / "workload.json"
    if digest(workload_path) != run["workload_sha256"]:
        raise ValueError("The workload differs from the recorded CUDA run")
    cal = index_prompts(read_json(folder / "calibration-inputs.json"))
    test = index_prompts(read_json(workload_path))
    if (
        len(cal) != settings["calibration"]
        or len(test) != settings["requests"]
        or not cal
        or not test
    ):
        raise ValueError("Incomplete calibration or evaluation prompt split")
    if cal.keys() & test.keys() or {r["source_id"] for r in cal.values()} & {
        r["source_id"] for r in test.values()
    }:
        raise ValueError("Calibration and evaluation prompts overlap")

    calibration = [
        {**row, **provenance}
        for _, row in observations(read_json(folder / "calibration-high.json"), cal, cap)
    ]
    predictions = []
    summary = read_json(folder / "summary.json")
    labels = {
        f"rep-{rep:02d}-{policy}"
        for rep in range(1, settings["repeats"] + 1)
        for policy in settings["variants"]
    }
    if not labels or summary.keys() != labels:
        raise ValueError("The run is missing one or more expected policy measurements")
    for label in sorted(labels):
        _, repeat, policy = label.split("-", 2)
        rows = read_json(folder / label / "requests.json")
        for prompt, row in observations(rows, test, cap):
            predicted = prompt["predicted_output_tokens"]
            error = abs(predicted - row["observed_output_tokens"])
            predictions.append(
                {
                    "repeat": int(repeat),
                    "policy": canonical_policy(policy),
                    **row,
                    "predicted_output_tokens": predicted,
                    "natural_absolute_error_tokens": error if row["stop_reason"] == "eos" else None,
                    "arrival_s": prompt["arrival_s"],
                    "deadline_s": prompt["deadline_s"],
                    **provenance,
                }
            )

    files = {"predictor-calibration.csv": calibration, "prediction-results.csv": predictions}
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        for name, records in files.items():
            with (Path(temp) / name).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
        for name in files:
            (Path(temp) / name).replace(folder / name)
    return {name: len(rows) for name, rows in files.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder", type=Path, help="Directory containing run.json")
    args = parser.parse_args()
    try:
        counts = export_prediction_data(args.run_folder)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"Cannot export prediction data: {exc}\n")
    for name, count in counts.items():
        print(f"{args.run_folder / name} ({count} rows)")


if __name__ == "__main__":
    main()

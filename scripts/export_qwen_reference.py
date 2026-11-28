"""Build a length-prediction dataset from published Qwen math completions."""

import argparse
import csv
from pathlib import Path

from recovery_serving.live_data import MATH, MODEL, REVISION, load_prompts, split_prompts
from recovery_serving.scheduling import LengthPredictor, OnlineRequest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/live"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)

    def encode(text):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True
        )

    # Each of the 100 distinct problems has 128 sampled completions in this revision.
    prompts = load_prompts("qwen-math", args.data_dir)
    cal, test = split_prompts(prompts, encode, 80, 20, tokenizer.model_max_length, seed=42)
    predictor = LengthPredictor(
        (len(p.tokens), length) for p in cal for length in p.source.reference_outputs
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "split",
                "source_id",
                "completion_index",
                "reserve_qwen_input_tokens",
                "published_output_tokens",
                "predicted_output_tokens",
                "dataset_revision",
            ]
        )
        for split, cohort in (("calibration", cal), ("evaluation", test)):
            for p in cohort:
                size = len(p.tokens)
                pred = (
                    predictor.remaining(OnlineRequest(p.source.source_id, 0, 0, size))
                    if split == "evaluation"
                    else None
                )
                for i, observed in enumerate(p.source.reference_outputs):
                    writer.writerow([split, p.source.source_id, i, size, observed, pred, MATH])
    print(args.output)


if __name__ == "__main__":
    main()

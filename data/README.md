# Data

Keep versioned descriptions of workload sources here. Large traces, datasets, and
model weights are ignored by Git. Each measured run should retain the exact trace
or its immutable source revision and hash. Avoid committing private prompt text.

## Precision simulator inputs

[`precision/README.md`](precision/README.md) identifies the accepted calibration ZIP
and its expected SHA-256. Place that ZIP locally in `data/precision/`, or supply its
path through `RESERVE_SIM_EVIDENCE` or `reserve-sim --evidence PATH`. Only the setup
instructions and synthetic numeric correctness traces are committed; calibration
archives and generated results remain outside Git.

## Qwen predictor inputs for the measured runs

[`qwen-jitserve-prediction-inputs.csv`](qwen-jitserve-prediction-inputs.csv) lists every prompt in the seed-42 quick GPU cohort (4 calibration, 6 evaluation) and nominal GPU cohort (24 calibration, 24 evaluation). Each row identifies the source prompt and its Qwen-tokenized input length. The two hashes identify the normalized prompt text and chat-formatted token IDs using the same serialization as the live runner. The inputs were reconstructed from the pinned JITServe release and tokenizer. The numeric suffix of each JITServe ID is the zero-based index in the source JSON array. Prompts are disjoint within each preset. Compare rows only within the selected preset.

On your GPU, `calibration-high.json` adds the number of tokens Qwen actually generated for each training prompt. Run `python -m recovery_serving.prediction_data PATH_TO_CUDA_RUN` to export those observations and the recorded outcomes for held-out prompts. Join to this input table by preset and prompt group. [JITServe trace](https://github.com/UIUC-MLSys/JITServe/blob/ef3ab0c3f3cf42baa6dc3f928bee7675c2efa0c6/traces/lmsys.json) · [Qwen tokenizer revision](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306)

## Offline BurstGPT scheduler sample

`burstgpt-scheduler-sample.csv` contains all ChatGPT conversation records in the original half-open timestamp intervals [28800, 30900) and [126000, 126300) of `BurstGPT_1.csv` at revision `d895a53bb7b8ec137d0d2fe203b335835a78c10a`. The first interval has 32 successful calibration requests and 3 zero-response failures. The second has 12 successful evaluation requests. Filtering retains source order, removes the aggregate token-count column and adds the original CSV line number (header on line 1). Original timestamps and input/output counts are unchanged. The experiment derives deadlines separately.

Data by Yuxin Wang and coauthors, **BurstGPT**, distributed under CC BY 4.0. [Original dataset and attribution](https://github.com/HPMLL/BurstGPT/tree/d895a53bb7b8ec137d0d2fe203b335835a78c10a) · [License](https://github.com/HPMLL/BurstGPT/blob/d895a53bb7b8ec137d0d2fe203b335835a78c10a/LICENSE)

| File | SHA-256 |
| --- | --- |
| Upstream `BurstGPT_1.csv` | `46fc9480ef0b748ecb2b51d512ff08c196b031782cbe6f78e28044d768e86d5a` |
| Bundled excerpt (LF line endings) | `712614577f0974a9558a3ff1e352f46bf901ac565b35d73fa096ef5373ddfad7` |

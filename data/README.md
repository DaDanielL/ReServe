# Data

Keep versioned descriptions of workload sources here. Large traces, datasets, and
model weights are ignored by Git. Each measured run should retain the exact trace
or its immutable source revision and hash. Avoid committing private prompt text.

## Offline BurstGPT scheduler sample

`burstgpt-scheduler-sample.csv` contains all ChatGPT conversation records in the original half-open timestamp intervals [28800, 30900) and [126000, 126300) of `BurstGPT_1.csv` at revision `d895a53bb7b8ec137d0d2fe203b335835a78c10a`. The first interval has 32 successful calibration requests and 3 zero-response failures. The second has 12 successful evaluation requests. Filtering retains source order, removes the aggregate token-count column and adds the original CSV line number (header on line 1). Original timestamps and input/output counts are unchanged. The experiment derives deadlines separately.

Data by Yuxin Wang and coauthors, **BurstGPT**, distributed under CC BY 4.0. [Original dataset and attribution](https://github.com/HPMLL/BurstGPT/tree/d895a53bb7b8ec137d0d2fe203b335835a78c10a) · [License](https://github.com/HPMLL/BurstGPT/blob/d895a53bb7b8ec137d0d2fe203b335835a78c10a/LICENSE)

| File | SHA-256 |
| --- | --- |
| Upstream `BurstGPT_1.csv` | `46fc9480ef0b748ecb2b51d512ff08c196b031782cbe6f78e28044d768e86d5a` |
| Bundled excerpt (LF line endings) | `712614577f0974a9558a3ff1e352f46bf901ac565b35d73fa096ef5373ddfad7` |

"""Write a report index and visual summaries from the completed result tables."""

import csv


def markdown_table(columns, rows):
    def line(values):
        return "| " + " | ".join(values) + " |"

    def display(value):
        if value is None or value == "":
            return "—"
        return f"{value:.3f}" if isinstance(value, float) else str(value)

    return "\n".join(
        [
            line(columns),
            line(["---"] * len(columns)),
            *(line([display(value) for value in row]) for row in rows),
        ]
    )


def read_table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def mib(value):
    return float(value) / 1024**2 if value else None


def simulation_sections(output):
    baseline = read_table(output / "baseline/comparison.csv")
    probes = read_table(output / "recovery/probe-comparison.csv")
    yield f"""## Calibrated baseline

The suite ran {len(baseline)} T4-profile-backed CPU replays. The steady and burst
workloads cross two memory layouts and eight settings. Restore deficit, staging,
evictions, deadlines, and per-run logs are in the [baseline results](baseline/comparison.csv).

{
        markdown_table(
            (
                "Load",
                "Layout",
                "Policy",
                "Completed",
                "On time",
                "Peak live KV (MiB)",
                "Peak restore deficit (MiB)",
                "Stable FP16 after burst (ms)",
            ),
            (
                (
                    r["workload"],
                    r["layout"],
                    r["variant"],
                    f"{r['completed']}/{r['offered']}",
                    r["on_time"],
                    r["peak_live_kv_mib"],
                    r["post_burst_peak_restore_deficit_mib"],
                    float(r["stable_post_burst_ms"]) if r["stable_post_burst_ms"] else None,
                )
                for r in baseline
            ),
        )
    }
"""
    recorded = (
        f"{len(probes)} matched runs."
        if probes
        else "This workload yielded no qualifying recovery points."
    )
    yield f"""## Matched recovery

{recorded} The [frozen probe plan](recovery/probe_plan.json) records every selected
arrival. [Probe results](recovery/probe-comparison.csv) include short and long
request latency, cache pressure, and paired recovery changes.
"""


def live_sections(output):
    rows = read_table(output / "comparison.csv")
    yield f"""## Measured CUDA results

The same measured calibration, JITServe prompts, and 20-second request budgets
are used for both arrival schedules. Peak allocated memory is the PyTorch allocator
counter. Peak live KV is the size of the request-owned cache contents, derived from
the number of cached positions. Natural endings and capped generations are counted
separately in the [combined comparison](comparison.csv).

{
        markdown_table(
            (
                "Load",
                "Repeat",
                "Policy",
                "Natural endings",
                "On time",
                "P95 TTFT (s)",
                "Peak KV (MiB)",
                "Peak allocated (MiB)",
                "Recovery",
                "Recovery (s)",
            ),
            (
                (
                    r["workload"],
                    r["repeat"],
                    r["policy"],
                    f"{r['natural_eos']}/{r['requests']}",
                    r["deadline_met"],
                    float(r["p95_ttft_s"]),
                    mib(r["peak_live_kv_bytes"]),
                    mib(r["peak_allocated_bytes"]),
                    r["recovery_status"],
                    float(r["recovery_s"]) if r["recovery_s"] else None,
                )
                for r in rows
            ),
        )
    }

| Workload | Per-policy results | Qwen calibration | Predictions and observed lengths |
| --- | --- | --- | --- |
| Steady | [Comparison](steady/live-comparison.csv) | [Calibration](steady/predictor-calibration.csv) | [Predictions](steady/prediction-results.csv) |
| Burst | [Comparison](burst/live-comparison.csv) | [Calibration](burst/predictor-calibration.csv) | [Predictions](burst/prediction-results.csv) |
"""


def write_report(output, simulator):
    scope = (
        "This run models request execution and memory with the accepted Tesla T4 FP16/AWQ calibration."
        if simulator
        else "This run measures the Qwen CUDA backend with dense KV caches and packed-W4 MLP swaps."
    )
    sections = simulation_sections(output) if simulator else live_sections(output)
    figures = sorted(output.rglob("*.png"))
    report = [
        "# ReServe experiment results",
        f"{scope} [Run manifest](experiment-run.json)",
        *sections,
    ]
    if figures:
        report.append(
            "## Figures\n\n"
            + "\n".join(
                f"- [{p.stem.replace('-', ' ')}]({p.relative_to(output).as_posix()})"
                for p in figures
            )
        )
    (output / "report.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")


def plot_simulator(output, baseline, probes):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    burst = [row for row in baseline if row["workload"] == "burst"]
    labels = list(dict.fromkeys(r["variant"] for r in burst))
    layouts = list(dict.fromkeys(r["layout"] for r in burst))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained", sharey=True)
    for i, (layout, color) in enumerate(zip(layouts, ("#335b82", "#a65230"))):
        cases = {r["variant"]: r for r in burst if r["layout"] == layout}
        positions = [j + (i - 0.5) * 0.35 for j in range(len(labels))]
        for ax, field, scale, xlabel in (
            (axes[0], "peak_live_kv_mib", 1, "Peak live KV (MiB)"),
            (axes[1], "p95_ttft_ms_observed", 1000, "P95 time to first token (s)"),
        ):
            ax.barh(
                positions,
                [cases[label][field] / scale for label in labels],
                height=0.32,
                label=layout.replace("_", " "),
                color=color,
            )
            ax.set_xlabel(xlabel)
            ax.set_axisbelow(True)
            ax.grid(axis="x", alpha=0.25)
    axes[0].set_yticks(range(len(labels)), [s.replace("_", " ") for s in labels])
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False)
    fig.suptitle("Burst replay calibrated with Tesla T4 profiles")
    fig.savefig(output / "simulator-burst.png", dpi=160)
    plt.close(fig)
    if not probes:
        return
    pairs = list(dict.fromkeys((r["layout"], r["workload"]) for r in probes))
    fig, ax = plt.subplots(figsize=(8, max(3, 0.4 * len(pairs) + 1)), layout="constrained")
    for policy, marker, color, offset in (
        ("space-based", "o", "#167071", -0.12),
        ("drain", "s", "#a65230", 0.12),
    ):
        points = [
            (
                r["stable_recovery_delta_vs_time_ms"],
                pairs.index((r["layout"], r["workload"])) + offset,
            )
            for r in probes
            if r["variant"] == policy and r["stable_recovery_delta_vs_time_ms"] is not None
        ]
        if points:
            x, y = zip(*points)
            ax.scatter(x, y, label=policy, marker=marker, color=color)
    ax.axvline(0, linestyle="--", color="#666666")
    ax.set_yticks(
        range(len(pairs)), [f"{layout.replace('_', ' ')} · {case}" for layout, case in pairs]
    )
    ax.invert_yaxis()
    ax.set_xlabel("Stable FP16 recovery difference from time-based (ms)")
    ax.set_title("Matched post-burst recovery probes")
    if ax.collections:
        ax.legend(frameon=False)
    fig.savefig(output / "simulator-recovery.png", dpi=160)
    plt.close(fig)

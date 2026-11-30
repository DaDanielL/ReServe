"""Tabular and visual reports for measured scheduler experiments."""

import csv
import json
from pathlib import Path


def live_runs(folder):
    """Index measurements by repetition and current policy, keeping their original paths."""
    from recovery_serving.scheduling import canonical_policy

    summaries = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    runs = {}
    for label, stats in summaries.items():
        prefix, repeat, policy = label.split("-", 2)
        key = (int(repeat), canonical_policy(policy))
        if prefix != "rep" or key in runs:
            raise ValueError(f"Invalid or duplicate measurement {label} in {folder}")
        runs[key] = (folder / label, stats)
    return runs


def write_live_csv(output_folder):
    """Summarize a live run. Paired differences use time-based admission as the baseline."""
    folder = Path(output_folder)
    runs = live_runs(folder)
    manifest = folder / "run.json"
    metadata = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    hardware = metadata.get("hardware", {})

    from recovery_serving.metrics import percentile

    group_fields = (
        "requests",
        "natural_eos",
        "length_capped",
        "deadline_met",
        "deadline_attainment",
        "deadline_goodput_rps",
        "generated_tokens_per_s",
        "p95_ttft_s",
        "p95_tpot_s",
        "p95_queue_s",
        "p95_e2e_natural_s",
        "low_switches",
    )
    extended_fields = (
        "generated_tokens",
        "quantized_token_fraction",
        "layer_commits",
        "switch_elapsed_s",
        "forecast_deferred_requests",
        "decision_p95_us",
        "peak_live_kv_tokens",
        "peak_live_kv_bytes",
        "fp16_logical_kv_capacity_tokens",
        "peak_live_kv_above_fp16_tokens",
        "peak_allocated_bytes",
        "peak_reserved_bytes",
    )
    output = []
    for (repeat, policy), (path, stats) in sorted(runs.items()):
        reference = runs.get((repeat, "time-based"))
        baseline_stats = reference[1] if reference else None
        requests = json.loads((path / "requests.json").read_text(encoding="utf-8"))
        long_group = stats["by_reference_length"]["long"]
        common = {
            "repeat": repeat,
            "policy": policy,
            "measurement_kind": metadata.get("measurement_kind"),
            "device": hardware.get("device"),
            "device_name": hardware.get("device_name"),
            "model": hardware.get("model"),
            "model_revision": hardware.get("revision"),
            "weight_backend": metadata.get("weight_backend"),
        }
        common.update({field: stats[field] for field in group_fields})
        common.update({field: stats.get(field) for field in extended_fields})
        common.update(
            {
                "p99_ttft_s": percentile([r["ttft_s"] for r in requests], 0.99),
                "p99_e2e_natural_s": percentile(
                    [r["e2e_s"] for r in requests if r["status"] == "eos"], 0.99
                ),
                "p95_admission_wait_s": stats.get("p95_admission_wait_s"),
                "p95_dispatch_wait_s": stats.get("p95_dispatch_wait_s"),
                "long_offered": long_group["offered"],
                "long_on_time": long_group["on_time"],
                "long_capped": long_group["length_capped"],
                "long_p95_queue_s": long_group["p95_queue_s"],
            }
        )
        common["goodput_delta_vs_time_based_rps"] = (
            stats["deadline_goodput_rps"] - baseline_stats["deadline_goodput_rps"]
            if baseline_stats
            else None
        )
        ref = (
            {(e["burst_start_s"], e["burst_end_s"]): e for e in baseline_stats["burst_recovery"]}
            if baseline_stats
            else {}
        )
        episodes = stats["burst_recovery"] or [{"status": "no_burst"}]
        for episode in episodes:
            start, end = episode.get("burst_start_s"), episode.get("burst_end_s")
            baseline = ref.get((start, end), {})
            delta = None
            if episode["status"] == baseline.get("status") == "recovered":
                delta = episode["recovery_s"] - baseline["recovery_s"]
            output.append(
                {
                    **common,
                    "burst_start_s": start,
                    "burst_end_s": end,
                    "recovery_status": episode["status"],
                    "recovery_s": episode.get("recovery_s"),
                    "observed_until_s": episode.get("observed_until_s"),
                    "time_based_recovery_status": baseline.get(
                        "status",
                        "no_burst"
                        if baseline_stats and not baseline_stats["burst_recovery"]
                        else None,
                    ),
                    "recovery_delta_vs_time_based_s": delta,
                }
            )
    if not output:
        raise ValueError("No policy measurements in " + str(folder))
    destination = folder / "live-comparison.csv"
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    return destination


def write_live_plots(folder):
    """Render a CUDA comparison containing time-based and space-based admission."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    folder = Path(folder)
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    runs = live_runs(folder)
    if not str(meta["hardware"]["device"]).startswith("cuda") or not {
        (1, "space-based"),
        (1, "time-based"),
    }.issubset(runs):
        return
    event_path = runs[1, "space-based"][0] / "events.jsonl"
    with event_path.open(encoding="utf-8") as stream:
        events = [json.loads(line) for line in stream if line.strip()]
    initial = next(e for e in events if e["event"] == "initial_mode")
    staging = meta["settings"]["staging_blocks"]
    iterations = [e for e in events if e["event"] == "iteration"]
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    for i, (start, end) in enumerate(meta["offline_bursts_s"]):
        ax.axvspan(start, end, color="#d2c49c", alpha=0.35, label="Trace burst" if i == 0 else None)
    for field, label, color in [
        ("kv_tokens_before_release", "Before KV release", "#36688d"),
        ("kv_tokens", "After KV release", "#08937f"),
    ]:
        ax.step(
            [e["time_s"] for e in iterations],
            [e[field] for e in iterations],
            where="post",
            color=color,
            label=label,
        )
    if "capacities_blocks" in initial:
        times, limits = [initial["time_s"]], [float("nan")]
        for e in events:
            if e["event"] == "layer_committed":
                q = e["target_q"]
                times.append(e["time_s"])
                limits.append(
                    16 * (initial["capacities_blocks"][q - 1] - staging) if q else float("nan")
                )
        ax.step(
            times,
            limits,
            where="post",
            color="#202226",
            ls="--",
            label="Next layer restore limit (tokens)",
        )
    else:
        target_tokens = 16 * max(1, initial["high_blocks"] - staging)
        ax.axhline(
            target_tokens, color="#202226", ls="--", label="Restore target (token equivalent)"
        )
    for event, label, color in [
        ("low_active", "Low active", "#9e4d1b"),
        ("restore_requested", "Restore requested", "#70489c"),
        ("high_ready", "High ready", "#127135"),
    ]:
        for i, e in enumerate(e for e in events if e["event"] == event):
            ax.axvline(e["time_s"], color=color, ls=":", label=label if i == 0 else None)
    ax.set(
        title="Space-based admission · repetition 1",
        xlabel="Elapsed time (s)",
        ylabel="Logical KV tokens",
    )
    ax.legend(fontsize=8, ncol=3)
    fig.text(
        0.01,
        -0.035,
        "Each request is rounded to 16-token blocks for admission. Lines show unrounded token counts.",
        fontsize=8,
    )
    fig.savefig(folder / "gpu-occupancy.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    colors = {
        "fixed_high": "#6b6b6b",
        "fixed_low": "#a66f18",
        "pressure": "#7762ab",
        "fcfs": "#543889",
        "length-based": "#8a5431",
        "time-based": "#37669d",
        "drain": "#189383",
        "space-based": "#ba462b",
    }
    statuses = ["fixed_mode", "no_switch", "censored", "no_burst"]
    fig, (timed, other) = plt.subplots(
        1, 2, sharey=True, figsize=(10, 5), width_ratios=(1.5, 1), layout="constrained"
    )
    paired, present = {}, set()
    for (rep, policy), (_, stats) in sorted(runs.items()):
        present.add(policy)
        goodput = stats["deadline_goodput_rps"]
        for episode in stats["burst_recovery"] or [{"status": "no_burst"}]:
            status = episode["status"]
            if status == "recovered":
                x = episode["recovery_s"]
                key = (rep, episode["burst_start_s"], episode["burst_end_s"])
                paired.setdefault(key, {})[policy] = (x, goodput)
                timed.scatter(x, goodput, color=colors[policy], s=36, zorder=3, alpha=0.85)
            else:
                offset = 0.055 * (list(colors).index(policy) - (len(colors) - 1) / 2)
                other.scatter(
                    statuses.index(status) + offset, goodput, color=colors[policy], s=36, alpha=0.8
                )
    for pairs in paired.values():
        if "time-based" in pairs and "space-based" in pairs:
            timed.plot(*zip(pairs["time-based"], pairs["space-based"]), color=".65", lw=1, zorder=1)
    timed.set(
        title="Episodes with measured recovery",
        xlabel="High ready minus burst end (s)",
        ylabel="On-time completions/s",
    )
    other.set(title="Episodes without a recovery time", xlim=(-0.4, 3.4))
    other.set_xticks(
        range(len(statuses)), ["Fixed mode", "No switch", "Censored", "No burst"], rotation=20
    )
    handles = [
        Line2D([], [], marker="o", ls="", color=c, label=p.replace("_", " "))
        for p, c in colors.items()
        if p in present
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("GPU recovery and deadline goodput · paired time-based and space-based admissions")
    fig.savefig(folder / "gpu-recovery-goodput.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

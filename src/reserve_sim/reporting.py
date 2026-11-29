"""Explicit censoring, denominator definitions and reproducible output files."""

import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

from .artifacts import canonical_hash


def quantile(values, p):
    if not values:
        return None
    values = sorted(values)
    index = (len(values) - 1) * p
    low = int(index)
    high = min(low + 1, len(values) - 1)
    return values[low] + (index - low) * (values[high] - values[low])


def request_rows(sim):
    rows = []
    for req in sim.requests:
        state = sim.states[req.request_id]
        ttft = None if state.first_token_ms is None else state.first_token_ms - req.arrival_ms
        e2e = None if state.completed_ms is None else state.completed_ms - req.arrival_ms
        has_slo = req.deadline_ms is not None or req.ttft_slo_ms is not None
        success = None
        if has_slo and state.status != "not_arrived":
            success = (
                state.status == "completed"
                and (req.deadline_ms is None or state.completed_ms <= req.deadline_ms)
                and (req.ttft_slo_ms is None or ttft <= req.ttft_slo_ms)
            )
        itls = [b - a for a, b in zip(state.token_times_ms, state.token_times_ms[1:])]
        rows.append(
            {
                "request_id": req.request_id,
                "arrival_ms": req.arrival_ms,
                "prompt_tokens": req.prompt_tokens,
                "max_new_tokens": req.max_new_tokens,
                "status": state.status,
                "reason": state.reason,
                "admitted_ms": state.admitted_ms,
                "first_token_ms": state.first_token_ms,
                "completed_ms": state.completed_ms,
                "ttft_ms": ttft,
                "e2e_ms": e2e,
                "queue_ms": None
                if state.admitted_ms is None
                else state.admitted_ms - req.arrival_ms,
                "generated_tokens": state.generated_tokens,
                "cached_tokens": state.cached_tokens,
                "deadline_ms": req.deadline_ms,
                "ttft_slo_ms": req.ttft_slo_ms,
                "slo_success": success,
                "itl_mean_ms": None if not itls else sum(itls) / len(itls),
                "itl_p95_ms": quantile(itls, 0.95),
                "censored": state.status in ("waiting", "active", "prefilling"),
            }
        )
    return rows


def recovery_episodes(sim, burst_end_ms=None):
    events, episodes, current = sim.recorder.events, [], None
    for e in events:
        if e["event"] == "assignment_committed_old_backing_released":
            if e["previous_q"] == 0 and e["q"] > 0:
                current = {"first_drop_commit_ms": e["time_ms"], "fp16_ready_ms": None}
                episodes.append(current)
            elif current is not None and e["q"] == 0:
                current["fp16_ready_ms"] = e["time_ms"]
                current = None
    for i, episode in enumerate(episodes):
        start = episode["first_drop_commit_ms"]
        ready = episode["fp16_ready_ms"]
        end = ready if ready is not None else sim.loop.now
        within = [e for e in events if start <= e["time_ms"] <= end]

        def first(predicate):
            return next((e["time_ms"] for e in within if predicate(e)), None)

        episode.update(
            {
                "episode_id": i,
                "first_next_restore_feasible_ms": first(
                    lambda e: (
                        e["event"] == "controller_observation"
                        and e["next_restore_physically_feasible"]
                    )
                ),
                "first_full_restore_feasible_ms": first(
                    lambda e: (
                        e["event"] == "controller_observation"
                        and e["full_restore_physically_feasible"]
                    )
                ),
                "first_restore_threshold_condition_ms": first(
                    lambda e: e["event"] == "controller_observation" and e["restore_eligible"]
                ),
                "first_restore_hysteresis_eligible_ms": first(
                    lambda e: (
                        e["event"] == "controller_observation"
                        and e["reason"] == "sustained_restore"
                    )
                ),
                "first_restore_start_ms": first(
                    lambda e: (
                        e["event"] == "destination_reserved_copy_started" and e["target_q"] < e["q"]
                    )
                ),
                "recovery_censored": ready is None,
                "burst_end_ms_offline_only": burst_end_ms,
                "post_burst_recovery_ms": None
                if ready is None or burst_end_ms is None
                else max(0, ready - burst_end_ms),
                "recovered_before_burst_end": ready is not None
                and burst_end_ms is not None
                and ready < burst_end_ms,
            }
        )
        next_drop = next(
            (
                e["time_ms"]
                for e in events
                if ready is not None
                and e["time_ms"] > ready
                and e["event"] == "destination_reserved_copy_started"
                and e["target_q"] > e["q"]
            ),
            None,
        )
        stable = (
            ready is not None
            and ready + 1000 <= sim.loop.now
            and (next_drop is None or next_drop >= ready + 1000)
        )
        episode["stable_fp16_for_1s"] = stable
        episode["stable_recovery_confirmed_ms"] = ready + 1000 if stable else None
        episode["first_subsequent_fp16_work_ms"] = next(
            (
                o["started_ms"]
                for o in sim.operations
                if ready is not None and o["started_ms"] >= ready and o["q"] == 0
            ),
            None,
        )
    return episodes


def summarize(sim, burst_end_ms=None):
    rows = request_rows(sim)
    arrived = [r for r in rows if r["status"] != "not_arrived"]
    done = [r for r in arrived if r["status"] == "completed"]
    slo_rows = [r for r in arrived if r["slo_success"] is not None]
    successes = sum(bool(r["slo_success"]) for r in slo_rows)
    exposure = {str(q): 0 for q in range(29)}
    for state in sim.states.values():
        for q in state.token_q:
            exposure[str(q)] += 1
    total_tokens = sum(exposure.values())
    duration_s = sim.loop.now / 1000
    timeline, at, q = {str(q): 0.0 for q in range(29)}, 0.0, sim.recorder.events[0]["q"]
    for e in sim.recorder.events:
        if e["event"] == "assignment_committed_old_backing_released":
            timeline[str(q)] += e["time_ms"] - at
            at, q = e["time_ms"], e["q"]
    timeline[str(q)] += sim.loop.now - at
    episodes = recovery_episodes(sim, burst_end_ms)
    resident, max_resident = set(), 0
    for e in sim.recorder.events:
        if e["event"] == "kv_allocated_for_operation":
            resident.add(e["request_id"])
            max_resident = max(max_resident, len(resident))
        elif e["event"] == "request_completed":
            resident.discard(e["request_id"])
    return {
        "measurement_kind": "profile_backed_cpu_simulation",
        "stop_reason": sim.stop_reason,
        "horizon_ms": sim.horizon,
        "observed_until_ms": sim.loop.now,
        "offered_requests": len(rows),
        "arrived_requests": len(arrived),
        "completed_requests": len(done),
        "unsupported_requests": sum(r["status"] == "unsupported" for r in arrived),
        "unfinished_requests": sum(r["censored"] for r in arrived),
        "not_yet_arrived_requests": sum(r["status"] == "not_arrived" for r in rows),
        "throughput_requests_per_s": len(done) / duration_s if duration_s else None,
        "generated_tokens": total_tokens,
        "throughput_tokens_per_s": total_tokens / duration_s if duration_s else None,
        "slo_denominator_arrived_requests_with_declared_slo": len(slo_rows),
        "slo_successes": successes,
        "slo_attainment": successes / len(slo_rows) if slo_rows else None,
        "slo_goodput_requests_per_s": successes / duration_s if slo_rows and duration_s else None,
        "p95_ttft_ms_observed_first_tokens": quantile(
            [r["ttft_ms"] for r in arrived if r["ttft_ms"] is not None], 0.95
        ),
        "p95_e2e_ms_completed_only": quantile([r["e2e_ms"] for r in done], 0.95),
        "token_exposure_by_q": exposure,
        "quantized_token_fraction": sum(v for k, v in exposure.items() if k != "0") / total_tokens
        if total_tokens
        else None,
        "normalized_quantized_layer_token_fraction": sum(int(k) * v for k, v in exposure.items())
        / (28 * total_tokens)
        if total_tokens
        else None,
        "time_by_committed_q_ms": timeline,
        "max_resident_requests": max_resident,
        "max_live_blocks": max(e["live_blocks"] for e in sim.recorder.events),
        "peak_charged_bytes": max(e["charged_bytes"] for e in sim.recorder.events),
        "transitions": sum(
            e["event"] == "assignment_committed_old_backing_released" for e in sim.recorder.events
        ),
        "all_logged_budgets_ok": all(e["budget_ok"] for e in sim.recorder.events),
        "live_kv_evictions": 0,
        "final_q": sim.memory.q,
        "recovery_outcome": "no_drop" if not episodes else "episodes_recorded",
        "recovery_episodes": episodes,
        "independent_gpu_request_validation": "PENDING",
        "scheduler_gain_claim": False,
    }


def save_run(sim, output, workload):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = sim.manifest()
    source_root = Path(__file__).parent
    source_hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source_root.glob("*.py"))
    }
    manifest["source_files_sha256"] = source_hashes
    manifest["source_tree_sha256"] = canonical_hash(source_hashes)
    manifest["execution_environment"] = {"python": sys.version, "platform": platform.platform()}
    summary = summarize(sim, workload.get("analysis", {}).get("burst_end_ms"))
    for name, data in (
        ("manifest.json", manifest),
        ("workload.json", workload),
        ("summary.json", summary),
    ):
        (output / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    for name, data in (("events.jsonl", sim.recorder.events), ("operations.jsonl", sim.operations)):
        (output / name).write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in data))
    rows = request_rows(sim)
    with (output / "requests.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(rows[0]) if rows else ["request_id", "status"]
        )
        writer.writeheader()
        writer.writerows(rows)
    return summary

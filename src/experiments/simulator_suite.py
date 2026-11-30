"""Run the calibrated baseline and matched post-burst recovery study."""

EVIDENCE_NAME = "capacity_validation_20261128T034846_062427Z.zip"
REPLICAS = {"quick": 1, "full": 6}


def run_simulator(repo, output, evidence, preset):
    from recovery_serving.scheduler.joint_experiment import (
        LAYOUTS,
        VARIANT_NAMES,
        build_workloads,
        run_suite,
    )
    from recovery_serving.scheduler.recovery_study import run_recovery_study
    from reserve_sim.artifacts import AcceptedArtifacts

    from .report import plot_simulator

    artifacts = AcceptedArtifacts(evidence)
    trace = repo / "data" / "burstgpt-scheduler-sample.csv"
    workloads, calibration, provenance = build_workloads(trace, REPLICAS[preset], 20.0)
    baseline = output / "baseline"
    rows = run_suite(
        artifacts, workloads, calibration, provenance, baseline, LAYOUTS, VARIANT_NAMES
    )
    if any(row["stop_reason"] != "horizon" or not row["budget_ok"] for row in rows):
        raise RuntimeError(
            f"A baseline replay failed its checks. See {baseline / 'comparison.csv'}."
        )
    recovery = output / "recovery"
    probes = run_recovery_study(artifacts, baseline, recovery)
    if any(row["stop_reason"] != "horizon" or not row["budget_ok"] for row in probes):
        raise RuntimeError(
            f"A recovery replay failed its checks. See {recovery / 'probe-comparison.csv'}."
        )
    plot_simulator(output, rows, probes)

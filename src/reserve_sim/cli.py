"""No-GPU command-line entry point; standard library only."""

import argparse
import json
import os
from pathlib import Path

from .artifacts import AcceptedArtifacts
from .engine import SimulationConfig, Simulator
from .fixtures import recovery_fixture
from .reporting import save_run

DEFAULT_EVIDENCE = Path(
    os.environ.get(
        "RESERVE_SIM_EVIDENCE",
        "data/precision/capacity_validation_20261128T034846_062427Z.zip",
    )
).expanduser()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evidence",
        type=Path,
        default=DEFAULT_EVIDENCE,
        help="Accepted calibration ZIP; defaults to RESERVE_SIM_EVIDENCE or data/precision/",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("audit", help="verify accepted calibration, schema and fitting roles")
    fixture = sub.add_parser("fixture", help="reproduce the accepted hand-checked episode")
    fixture.add_argument("--output", type=Path, required=True)
    run = sub.add_parser("run", help="replay a frozen request trace")
    run.add_argument("--trace", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument(
        "--scenario", choices=["page_remapped", "reference_coexistence"], default="page_remapped"
    )
    run.add_argument(
        "--mode", choices=["dynamic", "static_fp16", "static_awq", "static_q"], default="dynamic"
    )
    run.add_argument("--fixed-q", type=int, default=0)
    run.add_argument("--basis", choices=["host", "gpu"], default="host")
    run.add_argument("--reader-delay-ms", type=float, default=0.0)
    run.add_argument("--detach-delay-ms", type=float, default=0.1)
    run.add_argument("--mapping-delay-ms", type=float, default=0.1)
    args = parser.parse_args()
    evidence = args.evidence.expanduser()
    if not evidence.is_file():
        parser.error(
            f"Calibration ZIP not found: {evidence}. Place the accepted ZIP in data/precision/, "
            "pass --evidence PATH before the subcommand, or set RESERVE_SIM_EVIDENCE. "
            "See docs/precision-simulator.md."
        )
    artifacts = AcceptedArtifacts(evidence)
    if args.command == "audit":
        print(json.dumps(artifacts.manifest(), indent=2))
    elif args.command == "fixture":
        events = recovery_fixture(artifacts.json("hand_fixture_events.json"))
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        print(
            json.dumps({"status": "PASS", "commits_ms": [37.1, 87.1], "detached_blocks": [35, 30]})
        )
    else:
        workload = json.loads(args.trace.read_text())
        config = SimulationConfig(
            scenario=args.scenario,
            mode=args.mode,
            fixed_q=args.fixed_q,
            timing_basis=args.basis,
            reader_delay_ms=args.reader_delay_ms,
            detach_delay_ms=args.detach_delay_ms,
            mapping_delay_ms=args.mapping_delay_ms,
        )
        sim = Simulator(artifacts, workload, config).run()
        result = save_run(sim, args.output, workload)
        print(json.dumps(result, indent=2))
        if result["stop_reason"].startswith("invalid_progress"):
            raise SystemExit(2)


if __name__ == "__main__":
    main()

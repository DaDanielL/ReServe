"""Launch the scheduler suite at its documented checkout path."""

import argparse
import sys
from pathlib import Path

CHECKOUT = Path(__file__).resolve().parents[1]


def use_checkout_source(repo):
    for root in (repo, CHECKOUT):
        source = root.resolve() / "src"
        if (source / "recovery_serving/scheduler/runner.py").is_file():
            sys.path.insert(0, str(source))
            return


if __name__ == "__main__":
    bootstrap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    bootstrap.add_argument("--repo", type=Path, default=Path.cwd())
    args, _ = bootstrap.parse_known_args()
    use_checkout_source(args.repo)
    from recovery_serving.scheduler.runner import main

    main()
else:
    use_checkout_source(CHECKOUT)
    from recovery_serving.scheduler import runner

    sys.modules[__name__] = runner

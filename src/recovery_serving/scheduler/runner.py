"""Compatibility entry point for the checkout experiment launcher."""

import sys

from experiments import legacy_runner

if __name__ == "__main__":
    legacy_runner.main()
else:
    sys.modules[__name__] = legacy_runner

"""Compatibility entry point for recovery_serving.scheduler.live."""

import sys

from .scheduler import live

if __name__ == "__main__":
    live.main()
else:
    sys.modules[__name__] = live

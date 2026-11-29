"""Compatibility import for recovery_serving.scheduler.live_benchmark."""

import sys

from .scheduler import live_benchmark

sys.modules[__name__] = live_benchmark

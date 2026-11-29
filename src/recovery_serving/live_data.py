"""Compatibility import for recovery_serving.scheduler.live_data."""

import sys

from .scheduler import live_data

sys.modules[__name__] = live_data

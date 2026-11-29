"""Compatibility import for recovery_serving.scheduler.replay."""

import sys

from .scheduler import replay

sys.modules[__name__] = replay

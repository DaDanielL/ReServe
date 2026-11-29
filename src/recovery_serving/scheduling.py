"""Compatibility import for recovery_serving.scheduler.admission."""

import sys

from .scheduler import admission

sys.modules[__name__] = admission

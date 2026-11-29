"""Compatibility import for recovery_serving.scheduler.experiment."""

import sys

from .scheduler import experiment

sys.modules[__name__] = experiment

"""Compatibility entry point for recovery_serving.scheduler.prediction_data."""

import sys

from .scheduler import prediction_data

if __name__ == "__main__":
    prediction_data.main()
else:
    sys.modules[__name__] = prediction_data

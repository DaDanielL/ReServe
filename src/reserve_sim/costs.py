"""The accepted same-dispatch interpolation contract; all durations are milliseconds."""

import math
import statistics
from functools import lru_cache

from .artifacts import require, text_bool


class UnsupportedShape(ValueError):
    pass


def dispatch(q, phase, batch, length):
    if q == 0:
        return "none"
    if phase == "prefill" and batch * length >= 1024:
        return "dequantize_matmul"
    return "native_GEMM_splitK8"


def enclosing(values, value):
    values = sorted(set(values))
    low = max((v for v in values if v <= value), default=None)
    high = min((v for v in values if v >= value), default=None)
    if low is None or high is None:
        raise UnsupportedShape("outside measured range")
    if low == high:
        return [(low, 1.0)]
    return [(low, (high - value) / (high - low)), (high, (value - low) / (high - low))]


class OperationCosts:
    def __init__(self, rows, basis="host"):
        require(basis in ("host", "gpu"), "Timing basis must be host or gpu")
        self.basis = basis
        self.metric = {
            "host": "synchronized_host_operation_ms_median",
            "gpu": "gpu_operation_ms_median",
        }[basis]
        self.rows = rows
        self.qs = sorted({int(r["q"]) for r in rows})

    def _shape(self, q, phase, batch, length):
        rows = [r for r in self.rows if int(r["q"]) == q and r["phase"] == phase]
        bs = enclosing([int(r["batch"]) for r in rows], batch)
        ns = enclosing([int(r["length"]) for r in rows], length)
        lookup = {(int(r["batch"]), int(r["length"])): r for r in rows}
        result, corners = 0.0, []
        for b, bw in bs:
            for n, nw in ns:
                row = lookup.get((b, n))
                if row is None:
                    raise UnsupportedShape("missing interpolation corner")
                if row["AWQ_dispatch"] != dispatch(q, phase, batch, length):
                    raise UnsupportedShape("kernel dispatch boundary")
                cost = float(row[self.metric])
                result += bw * nw * cost
                corners.append({"case_id": row["case_id"], "weight": bw * nw})
        return result, corners

    @lru_cache(maxsize=65536)
    def explain(self, q, phase, batch, length):
        if phase not in ("prefill", "decode"):
            raise UnsupportedShape("unsupported phase")
        if any(type(v) is not int for v in (q, batch, length)):
            raise UnsupportedShape("q, batch and length must be integers")
        result, parts = 0.0, []
        for other, weight in enclosing(self.qs, q):
            if dispatch(other, phase, batch, length) != dispatch(q, phase, batch, length):
                raise UnsupportedShape("precision endpoints use different kernel dispatch")
            value, corners = self._shape(other, phase, batch, length)
            result += weight * value
            parts.append({"q": other, "weight": weight, "corners": corners})
        require(math.isfinite(result) and result > 0, "Nonpositive cost")
        return {"duration_ms": result, "basis": self.basis, "components": parts}

    def duration(self, q, phase, batch, length):
        return self.explain(q, phase, batch, length)["duration_ms"]


class TransitionCosts:
    """One coherent original trial nearest each layer/direction's post-reader median."""

    def __init__(self, rows):
        self.samples = {}
        for layer in range(28):
            for direction in ("fp16_to_awq", "awq_to_fp16"):
                selected = [
                    r
                    for r in rows
                    if int(r["layer"]) == layer
                    and r["direction"] == direction
                    and r["phase"] == "idle"
                    and r["instrumentation"] == "timing"
                    and not text_bool(r["warmup"])
                    and text_bool(r["accepted_case"])
                ]
                require(len(selected) == 10, "Missing accepted directional trials")
                middle = statistics.median(
                    float(r["transition_after_prior_wait_host_ms"]) for r in selected
                )
                row = min(
                    selected,
                    key=lambda r: abs(float(r["transition_after_prior_wait_host_ms"]) - middle),
                )
                require(text_bool(row["host_pinned"]), "Unpinned transition source")
                self.samples[layer, direction] = row

    def sample(self, layer, direction):
        row = self.samples[layer, direction]
        return {
            "duration_ms": float(row["transition_after_prior_wait_host_ms"]),
            "gpu_copy_interval_ms": float(row["gpu_copy_interval_ms"]),
            "actual_copied_bytes": int(row["actual_copied_bytes"]),
            "case_id": row["case_id"],
            "repeat": int(row["repeat"]),
            "source": "original idle calibration; coherent trial nearest post-reader median",
            "includes_preparation_commit_release": True,
            "components_additive": False,
        }

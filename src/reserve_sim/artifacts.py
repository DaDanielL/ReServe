"""Read accepted artifacts without executing any code in the archive."""

import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ACCEPTED_SHA256 = "b2d7cfdda75f0b3587238c19bb1d233f2296c0753aee2a8c2f6bb24f876d275a"
MODELS = {
    "fp16": {
        "repo": "Qwen/Qwen2.5-1.5B-Instruct",
        "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    },
    "awq": {
        "repo": "Qwen/Qwen2.5-1.5B-Instruct-AWQ",
        "revision": "c5b72040769bfde6c5b562ae890f9657b0803f79",
    },
}


def canonical_hash(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_content_hash(record):
    require(
        record["content_sha256"]
        == canonical_hash({k: v for k, v in record.items() if k != "content_sha256"}),
        "Artifact content hash mismatch",
    )


def csv_rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def text_bool(value):
    if value in (True, "True", "true"):
        return True
    if value in (False, "False", "false"):
        return False
    raise ValueError(f"Not an explicit boolean: {value!r}")


class AcceptedArtifacts:
    """Only the frozen accepted bundle is admitted by this version of the loader."""

    def __init__(self, path):
        self.path = Path(path)
        raw = self.path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        require(self.sha256 == ACCEPTED_SHA256, "ZIP is not the frozen accepted calibration")
        with ZipFile(io.BytesIO(raw)) as archive:
            infos = archive.infolist()
            names = [i.filename for i in infos if not i.is_dir()]
            require(len(names) == len(set(names)), "Duplicate archive member")
            require(sum(i.file_size for i in infos) <= 512 * 1024**2, "Archive too large")
            for name in names:
                p = PurePosixPath(name)
                require(not p.is_absolute() and ".." not in p.parts, "Unsafe archive path")
            self._files = {name: archive.read(name) for name in names}
        manifest = self.json("file_hashes.json")
        require(set(self._files) == set(manifest) | {"file_hashes.json"}, "Manifest coverage")
        for name, record in manifest.items():
            data = self._files[name]
            require(len(data) == record["bytes"], f"Size mismatch: {name}")
            require(hashlib.sha256(data).hexdigest() == record["sha256"], f"Hash: {name}")
        self.metadata = self.json("metadata.json")
        self.spec = self.json("capacity_spec.json")
        self.order_record = self.json("prior/lis/layer_order.json")
        check_content_hash(self.spec)
        check_content_hash(self.order_record)
        require(self.spec["schema_version"] == 1, "Unsupported capacity schema")
        require(self.metadata["models"] == MODELS, "Checkpoint identity mismatch")
        require(
            self.metadata["completion_status"] == "COMPLETE_TARGETED_CHECKS_PASSED",
            "Incomplete calibration",
        )
        require(
            canonical_hash(
                {
                    k: self.metadata[k]
                    for k in ("settings", "models", "code_sha256", "input_bundle_sha256")
                }
            )
            == self.metadata["configuration_sha256"],
            "Run configuration hash mismatch",
        )
        require(
            self.spec["configuration_sha256"] == self.metadata["configuration_sha256"],
            "Capacity/run mismatch",
        )
        require(self.order_record["status"] == "FROZEN", "Order not frozen")
        require(self.spec["layer_order"] == self.order_record["order"], "Layer order mismatch")
        require(sorted(self.spec["layer_order"]) == list(range(28)), "Invalid layer path")
        settings = self.metadata["settings"]
        require(settings["performance_kernel"] == "native_Triton_GEMM_splitK8_SDPA", "Backend")
        require(settings["host_policy"] == "all_variants_pinned_no_silent_fallback", "Host")
        require(self.spec["validation"]["all_targeted_checks_passed"], "Validation gate")
        require(sum(self.spec["R_components_bytes"].values()) == self.spec["R_bytes"], "R sum")
        require(self.spec["H_bytes"] == math.ceil(self.spec["B_bytes"] * 0.05), "Headroom")
        coverage = self.json("coverage_audit.json")
        require(not coverage["failed_or_interrupted_attempts"], "Failed measurement attempts")
        for kind in ("operation", "transition"):
            require(
                coverage[f"planned_{kind}_cases"] == coverage[f"passed_{kind}_cases"],
                "Missing accepted cases",
            )
        for scenario in self.spec["scenarios"].values():
            for key in ("W_bytes", "D_drop_bytes", "D_restore_bytes"):
                require(len(scenario[key]) == 29, f"Incomplete {key}")
                require(all(type(v) is int and v >= 0 for v in scenario[key]), "Byte array")
        self.cost_rows = self.csv("canonical_cost_table.csv")
        require(len(self.cost_rows) == 192, "Canonical fitting table size")
        keys = set()
        for row in self.cost_rows:
            q, b, n = (int(row[k]) for k in ("q", "batch", "length"))
            key = q, row["phase"], b, n
            require(key not in keys, "Duplicate cost key")
            keys.add(key)
            require(q in (0, 1, 7, 14, 21, 28), "Validation q leaked into fitting")
            require(row["role"] in ("fit", "endpoint_refresh"), "Nonfitting cost role")
            require(
                row["configuration_sha256"] == canonical_hash(sorted(self.spec["layer_order"][:q])),
                "Cost configuration is not the frozen prefix",
            )
            require(row["layer_order_sha256"] == canonical_hash(self.spec["layer_order"]), "Order")
            require(text_bool(row["cleanup_verified"]), "Unverified cost case")
            require(int(row["trials"]) == 10, "Incomplete cost trials")
            for metric in ("gpu_operation_ms_median", "synchronized_host_operation_ms_median"):
                require(math.isfinite(float(row[metric])) and float(row[metric]) > 0, "Cost units")
        expected = {
            (q, phase, b, n)
            for q in (0, 1, 7, 14, 21, 28)
            for phase in ("prefill", "decode")
            for b in (1, 2, 4, 8)
            for n in (256, 512, 1024, 2048)
        }
        require(keys == expected, "Incomplete fit grid")
        self.switch_rows = self.csv("prior/switching/switch_trials.csv")
        self.integrity = {"archive_sha256": self.sha256, "verified_files": len(manifest)}

    def json(self, name):
        return json.loads(self._files[name])

    def csv(self, name):
        return csv_rows(self._files[name])

    def manifest(self):
        return {
            **self.integrity,
            "calibration_run_id": self.metadata["run_id"],
            "capacity_content_sha256": self.spec["content_sha256"],
            "layer_order_content_sha256": self.order_record["content_sha256"],
            "models": self.metadata["models"],
            "calibration_environment": self.metadata["sessions"][0]["environment"],
            "measured": ["forward operation costs", "synchronous whole-layer transition trials"],
            "derived": ["interpolated costs", "capacities from frozen W/R/H/B"],
            "assumed": ["KV block/page layout", "detachment/remapping", "serial execution"],
            "independent_request_trace_validation": "PENDING",
            "scheduler_comparison_ready": False,
        }

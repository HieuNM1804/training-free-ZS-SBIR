"""Validate the two independent photo-cost decompositions and the 12th locked trial."""

import csv
import hashlib
import json

import numpy as np

from experiments.ext1_visual_error_audit import (
    angular_report,
    burden_overlap,
    burden_report,
    candidate_ledger,
    verify,
)
from experiments.ext1_visual_error_audit.details import DIR, ROOT, load, sha
from experiments.ext1_visual_error_audit.verify_readout import verify_manifest

TABLES = {
    "burden": 36,
    "burden-cross": 10,
    "burden-deciles": 40,
    "angular": 8,
    "angular-contrasts": 28,
    "candidates-12": 12,
}
NAMES = ("burden-cost", "burden-quality", "angular-transfer", "angular-base")


def snapshot():
    out = {}
    for name, n in TABLES.items():
        f = DIR.parent / (name + ".csv")
        with f.open("r", encoding="utf8", newline="") as h:
            rows = list(csv.DictReader(h))
        assert len(rows) == n and all(
            None not in r and None not in r.values() for r in rows
        )
        assert len({tuple(r.items()) for r in rows}) == n
        if name == "candidates-12":
            assert len({r["trial"] for r in rows}) == n
            assert rows[-1]["trial"] == "angular" and all(
                float(r["passed_primary"]) == 0 for r in rows
            )
            assert max(rows, key=lambda r: float(r["mAP"]))["trial"] == "dc"
            assert f.read_bytes().startswith(
                (DIR.parent / "candidates-11.csv").read_bytes()
            )
        out[name] = sha(f)
    return out


def main():
    start = snapshot()
    z, meta = load("zero")
    replay = json.loads((DIR.parent / "angular-replay.json").read_text(encoding="utf8"))
    src = ROOT / "experiments/ext1_visual_error_audit/mvp/angular.py"
    assert sha(src) == replay["second_script"]
    check = b"    assert (h, k, d) == (12, 49, 64)\n"
    assert src.read_bytes().count(check) == 1
    assert (
        hashlib.sha256(src.read_bytes().replace(check, b"")).hexdigest()
        == replay["first_script"]
    )
    for key in NAMES:
        a, m = load(key)
        assert m["split"] == "sketchy_1" and m["seen"] == 0 and m["seed"] == 42
        assert (
            m["coverage"] == meta["coverage"] and m["checkpoint"] == meta["checkpoint"]
        )
        assert m["gpu"] == "Tesla T4"
        if key != "burden-quality":
            for col in ("source_id", "class_id", "photo_class"):
                np.testing.assert_array_equal(a[col], z[col])
        if key.startswith("angular-"):
            entry = replay["archives"][key]
            assert entry["queries"] == len(z["class_id"]) == 14179 and sorted(
                entry["fields"]
            ) == sorted(a)
            assert entry["first"] == entry["second"] == sha(DIR / (key + ".npz"))
    burden_report.report()
    burden_overlap.report()
    keep = angular_report.report()
    assert not keep
    candidate_ledger.report()
    assert snapshot() == start
    for name in ("transfer", "readout", "origins", "angular"):
        verify_manifest(name + "-sha256.txt")
    verify.main()
    print(
        "PASS | 4 archives, 6 identical tables, two bit-identical ranking runs and 12 trial decisions."
    )


if __name__ == "__main__":
    main()

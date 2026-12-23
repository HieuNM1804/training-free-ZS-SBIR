"""Reproduce the 11th Ext-1 trial, provenance and rank diagnostics from local records."""

import csv

import numpy as np

from experiments.ext1_visual_error_audit import (
    candidate_ledger,
    chord_report,
    exposure_report,
    loss_report,
    origins_report,
    selection_report,
    tie_report,
    verify,
    writer_report,
)
from experiments.ext1_visual_error_audit.details import DIR, load, sha
from experiments.ext1_visual_error_audit.verify_readout import verify_manifest

ARCHIVES = (
    "origins",
    "chord",
    "writer-base",
    "writer-transfer",
    "ties-fixed",
    "ties-writer",
    "selection-writer",
    "selection-rotated",
    "loss-change",
)
TABLES = {
    "origins": 7,
    "origins-layers": 27,
    "chord": 72,
    "writer": 8,
    "writer-contrasts": 19,
    "ties": 2,
    "selection": 4,
    "selection-agreement": 6,
    "selection-halves": 8,
    "selection-subsets": 9,
    "loss-change": 16,
    "loss-ranks": 6,
    "pair-exposure": 32,
    "margin-signs": 5,
    "candidates-11": 11,
}


def tables():
    files = {}
    for name, count in TABLES.items():
        p = DIR.parent / (name + ".csv")
        with p.open("r", encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == count and all(None not in r for r in rows)
        if name == "candidates-11":
            assert len({r["trial"] for r in rows}) == 11
            assert rows[-1]["trial"] == "writer" and all(
                float(r["passed_primary"]) == 0 for r in rows
            )
            assert (
                rows[int(np.argmax([float(r["mAP"]) for r in rows]))]["trial"] == "dc"
            )
        files[name] = sha(p)
    return files


def main():
    before = tables()
    z, zm = load("zero")
    assert len(z["photo_class"]) == 17100 and len(z["class_id"]) == 14179
    for k in ARCHIVES:
        a, m = load(k)
        assert (
            m["seen"] == 0
            and m["seed"] == 42
            and m["gpu"] == "Tesla T4"
            and m["split"] == "sketchy_1"
        )
        assert m["coverage"] == zm["coverage"] and m["checkpoint"] == zm["checkpoint"]
        for col in ("source_id", "class_id", "photo_class"):
            np.testing.assert_array_equal(a[col], z[col])
    origins_report.report()
    chord_report.report()
    passed = writer_report.report()
    assert not passed
    tie_report.report()
    selection_report.report()
    loss_report.report()
    exposure_report.report()
    candidate_ledger.report()
    assert tables() == before
    for name in ("transfer-sha256.txt", "readout-sha256.txt", "origins-sha256.txt"):
        verify_manifest(name)
    verify.main()
    print(
        "PASS | 9 checked archives, 15 tables reproduced identically and 11 trial decisions."
    )


if __name__ == "__main__":
    main()

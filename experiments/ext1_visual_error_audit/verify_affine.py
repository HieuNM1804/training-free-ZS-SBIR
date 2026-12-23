"""Reproduce the tables, eligibility decision, paired contrasts and reference scores."""

import csv

import numpy as np

from experiments.ext1_visual_error_audit import affine_report, candidate_ledger, verify
from experiments.ext1_visual_error_audit.details import DIR, sha
from experiments.ext1_visual_error_audit.verify_readout import verify_manifest

FILES = {
    "affine": 10,
    "affine-vs": 9,
    "affine-features": 2,
    "affine-effects": 4,
    "candidates-18": 18,
}


def rows(name):
    with (DIR.parent / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def snapshot():
    state = {}
    for k, n in FILES.items():
        records = rows(k)
        assert len(records) == n and len({tuple(row.items()) for row in records}) == n
        assert all(None not in row and None not in row.values() for row in records)
        f = DIR.parent / (k + ".csv")
        if k == "candidates-18":
            assert f.read_bytes().startswith(
                (DIR.parent / "candidates-17.csv").read_bytes()
            )
            assert (
                len({r["trial"] for r in records}) == 18
                and records[-1]["trial"] == "affine"
            )
        state[k] = sha(f)
    return state


def independent():
    scores = {r["case"]: float(r["mAP"]) for r in rows("affine")}
    bounds = {}
    for r in rows("affine-vs"):
        key = r["reference"]
        np.testing.assert_allclose(
            scores["plane"] - scores[key], float(r["delta"]), atol=1e-7, rtol=0
        )
        bounds[key] = float(r["low"])
    old = {r["context"] + r["states"]: float(r["mAP"]) for r in rows("broadcast-joint")}
    assert scores["fixed"] == old["full11"] and scores["uniform"] == old["off11"]
    assert scores["plane"] == float(rows("candidates-18")[-1]["mAP"])
    q, g, y, u = [scores[k] for k in ("sketch", "photo", "plane", "uniform")]
    ref = {
        "sketch": (q - u + y - g) / 2,
        "photo": (g - u + y - q) / 2,
        "difference": q - g,
        "interaction": y - q - g + u,
    }
    for r in rows("affine-effects"):
        np.testing.assert_allclose(
            float(r["estimate"]), ref[r["measure"]], atol=1e-7, rtol=0
        )
    assert set(bounds) == set(scores) - {"plane"}
    return scores["plane"] >= 71.39 and all(
        bounds[k] > 0 for k in ("fixed", "recorded", "uniform", "token", "oru")
    )


def main():
    before = snapshot()
    expected = independent()
    passed = affine_report.report()
    candidate_ledger.report()
    assert expected == passed and snapshot() == before
    for name in (
        "transfer",
        "readout",
        "origins",
        "angular",
        "bilinear",
        "direction",
        "correspondence",
        "bypass",
        "paths",
        "broadcast",
        "affine",
    ):
        verify_manifest(name + "-sha256.txt")
    verify.main()
    print("PASS | 5 identical tables, 18 trials, affine candidate retained", passed)


if __name__ == "__main__":
    main()

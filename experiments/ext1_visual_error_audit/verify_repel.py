"""Reproduce the tables, eligibility decision, paired contrasts and reference scores."""

import csv

import numpy as np

from experiments.ext1_visual_error_audit import candidate_ledger, repel_report, verify
from experiments.ext1_visual_error_audit.details import DIR, sha
from experiments.ext1_visual_error_audit.verify_readout import verify_manifest

FILES = {
    "repel": 10,
    "repel-vs": 9,
    "repel-features": 2,
    "repel-effects": 4,
    "repel-components": 4,
    "candidates-19": 19,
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
        if k == "candidates-19":
            assert f.read_bytes().startswith(
                (DIR.parent / "candidates-18.csv").read_bytes()
            )
            assert (
                len({r["trial"] for r in records}) == 19
                and records[-1]["trial"] == "repel"
            )
        state[k] = sha(f)
    return state


def independent():
    scores = {r["case"]: float(r["mAP"]) for r in rows("repel")}
    bounds = {}
    for r in rows("repel-vs"):
        key = r["reference"]
        np.testing.assert_allclose(
            scores["repel"] - scores[key], float(r["delta"]), atol=1e-7, rtol=0
        )
        bounds[key] = float(r["low"])
    old = {r["context"] + r["states"]: float(r["mAP"]) for r in rows("broadcast-joint")}
    assert scores["fixed"] == old["full11"]
    assert scores["repel"] == float(rows("candidates-19")[-1]["mAP"])
    q, g, y, u = [scores[k] for k in ("sketch", "photo", "repel", "fixed")]
    ref = {
        "sketch": (q - u + y - g) / 2,
        "photo": (g - u + y - q) / 2,
        "difference": q - g,
        "interaction": y - q - g + u,
    }
    for r in rows("repel-effects"):
        np.testing.assert_allclose(
            float(r["estimate"]), ref[r["measure"]], atol=1e-7, rtol=0
        )
    for row in rows("repel-components"):
        np.testing.assert_allclose(
            scores[row["first"]] - scores[row["second"]],
            float(row["estimate"]),
            rtol=0,
            atol=1e-7,
        )
    assert set(bounds) == set(scores) - {"repel"}
    return scores["repel"] >= 71.39 and all(
        bounds[k] > 0 for k in ("fixed", "recorded", "stop", "mask", "zero", "negate")
    )


def main():
    before = snapshot()
    expected = independent()
    passed = repel_report.report()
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
        "gain",
        "shift-size",
        "canvas",
        "sign",
        "repel",
    ):
        verify_manifest(name + "-sha256.txt")
    verify.main()
    print("PASS | 6 identical tables, 19 trials, repel candidate retained", passed)


if __name__ == "__main__":
    main()

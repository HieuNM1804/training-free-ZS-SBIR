"""Replay block-11 path interventions from per-query records and prior endpoints."""

import csv
import json

import numpy as np

from experiments.ext1_visual_error_audit import (
    candidate_ledger,
    paths_geometry_report,
    paths_report,
    verify,
)
from experiments.ext1_visual_error_audit.details import DIR, sha
from experiments.ext1_visual_error_audit.verify_readout import verify_manifest

FILES = {
    "paths": 10,
    "paths-contrasts": 28,
    "paths-contributions": 18,
    "paths-features": 2,
    "paths-geometry": 8,
    "paths-geometry-effects": 6,
    "candidates-17": 17,
}


def snapshot():
    state = {}
    for k, n in FILES.items():
        f = DIR.parent / (k + ".csv")
        with f.open(encoding="utf8", newline="") as h:
            rows = list(csv.DictReader(h))
        assert len(rows) == n and len({tuple(r.items()) for r in rows}) == n
        assert all(None not in r and None not in r.values() for r in rows)
        if k == "candidates-17":
            assert f.read_bytes().startswith(
                (DIR.parent / "candidates-16.csv").read_bytes()
            )
            assert len({r["trial"] for r in rows}) == n and rows[-1]["trial"] == "paths"
            assert all(float(r["passed_primary"]) == 0 for r in rows)
        state[k] = sha(f)
    data = {}
    for name in ("paths", "paths-geometry"):
        with (DIR.parent / (name + ".csv")).open(encoding="utf8") as f:
            for r in csv.DictReader(f):
                if name == "paths":
                    if r["corner"] not in ("recorded", "b1"):
                        data[r["corner"]] = [
                            float(r[k]) for k in ("mAP", "P100", "source10")
                        ]
                else:
                    data[r["side"] + "_" + r["corner"]].extend(
                        float(r[k]) for k in ("L", "relative", "H")
                    )
    html = (DIR.parent / "paths.html").read_text(encoding="utf8")
    assert json.loads(html.split("const data=", 1)[1].splitlines()[0]) == data
    return state


def independent():
    with (DIR.parent / "paths.csv").open(encoding="utf8") as f:
        results = {r["corner"]: float(r["mAP"]) for r in csv.DictReader(f)}
    with (DIR.parent / "paths-contributions.csv").open(encoding="utf8") as f:
        effects = {
            r["path"]: float(r["mean"])
            for r in csv.DictReader(f)
            if r["metric"] == "mAP"
        }
    for side in ("photo", "sketch"):
        values = {k: results[side + "_" + k] for k in ("11", "00", "01", "10")}
        direct = effects[side + "_direct"]
        mediated = effects[side + "_mlp"]
        np.testing.assert_allclose(
            direct + mediated, values["11"] - values["00"], atol=1e-6, rtol=0
        )
        np.testing.assert_allclose(
            direct - mediated, values["10"] - values["01"], atol=1e-6, rtol=0
        )
    for path in ("direct", "mlp"):
        np.testing.assert_allclose(
            effects[path + "_sketch_minus_photo"],
            effects["sketch_" + path] - effects["photo_" + path],
            atol=1e-6,
            rtol=0,
        )
    with (DIR.parent / "paths-features.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            assert (
                float(row["in_interaction"]) < 1e-5
                and float(row["out_interaction"]) > 0.01
            )


def main():
    before = snapshot()
    independent()
    passed = paths_report.report()
    assert not passed
    geo = paths_geometry_report.report()
    assert len(geo) == 6
    candidate_ledger.report()
    assert snapshot() == before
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
    ):
        verify_manifest(name + "-sha256.txt")
    verify.main()
    print(
        "PASS | Identical path intervention tables and ledger, with candidate retained",
        bool(passed),
    )


if __name__ == "__main__":
    main()

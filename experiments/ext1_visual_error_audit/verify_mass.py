"""Check the paired attenuation endpoints, pathway identities and device runs."""

import csv
import hashlib
import json

import numpy as np

from experiments.ext1_visual_error_audit import mass_report, verify
from experiments.ext1_visual_error_audit.details import DIR, ROOT, load, sha
from experiments.ext1_visual_error_audit.verify_readout import verify_manifest


def rows(k):
    with (DIR.parent / (k + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def snapshot():
    info = {}
    for k, n in (
        ("mass", 8),
        ("mass-variance", 2),
        ("mass-scope", 6),
        ("mass-side", 4),
    ):
        records = rows(k)
        assert len(records) == n and len({tuple(x.items()) for x in records}) == n
        assert all(None not in x and None not in x.values() for x in records)
        info[k] = sha(DIR.parent / (k + ".csv"))
    return info


def compare_files():
    _, meta = load("mass-base")
    code = ROOT / "experiments/ext1_visual_error_audit/mvp"
    source = (code / "mass.py").read_text(encoding="utf8")
    prior = (
        source.replace("for key, previous_error in err.items():", "for key in err:")
        .replace("                previous_error,", "                err[key],")
        .replace('"mass-replay-"', '"mass-"')
    )
    for m in meta["inputs"]:
        log = json.loads((DIR / ("mass-check-" + m["role"] + ".json")).read_bytes())
        a, b = log["inputs"]
        assert m == b and a["source"] == hashlib.sha256(prior.encode()).hexdigest()
        assert log["source"] == sha(code / "mass_check.py")
        assert all(a[k] == b[k] for k in a if k not in ("sha256", "source"))
        assert set(log["exact"]) == {"image", "position", "head"} and all(
            len(v) == 64 for v in log["exact"].values()
        )


def independent():
    d = {r["case"]: float(r["mAP"]) for r in rows("mass")}
    b, i, p, h, f, q, g = [
        d[k] for k in ("mask", "image", "position", "head", "zero", "sketch", "photo")
    ]
    v = {r["measure"]: float(r["estimate"]) for r in rows("mass-scope")}
    t = {r["measure"]: float(r["estimate"]) for r in rows("mass-side")}
    np.testing.assert_allclose(
        [
            v["total"],
            v["image"],
            v["structure"],
            v["position"] + v["head"],
            v["position"] - v["head"],
            v["interaction"],
            t["sketch"] + t["photo"],
            t["sketch"] - t["photo"],
            t["difference"],
            t["interaction"],
        ],
        [
            f - b,
            i - b,
            f - i,
            f - i,
            p - h,
            f - p - h + i,
            f - i,
            q - g,
            q - g,
            f - q - g + i,
        ],
        rtol=0,
        atol=1e-8,
    )
    for row in rows("mass-variance"):
        assert (
            abs(
                sum(
                    float(row[k]) for k in ("pct_position", "pct_head", "pct_remainder")
                )
                - 100
            )
            < 1e-8
        )
    low = {r["measure"]: float(r["low_bonf"]) for r in rows("mass-scope")}
    return [k for k in ("position", "head") if min(low["structure"], low[k]) > 0]


def main():
    before = snapshot()
    compare_files()
    expected = independent()
    assert expected == mass_report.report() and before == snapshot()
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
        "mass",
    ):
        verify_manifest(name + "-sha256.txt")
    verify.main()
    print(
        "PASS | 4 identical tables, 3 paired reference rankings, two device runs and decision",
        expected,
    )


if __name__ == "__main__":
    main()

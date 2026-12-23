"""Generate a self-contained figure from the checked Ext-1 diagnostics."""

import csv
import json
import math
from pathlib import Path

from experiments.ext1_visual_error_audit.details import DIR


def table(name):
    with (DIR.parent / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def render():
    stats = {(r["kind"], r["stage"]): r for r in table("relations-stages")}
    rows = {"patch": [], "cls": []}
    for row in table("disjoint-stages"):
        k, s = row["kind"], row["stage"]
        ref = stats.pop((k, s))
        values = [
            float(v)
            for v in [
                row["within_sketch"],
                row["within_photo"],
                row["cross_domain"],
                ref["partial"],
                ref["low"],
                ref["high"],
            ]
        ]
        assert all(math.isfinite(v) and abs(v) <= 1.000001 for v in values)
        assert (
            abs((values[0] + values[1]) / 2 - values[2] - float(row["repeat"])) < 1e-8
        )
        rows[k].append([s, *values])
    assert not stats and len(rows["patch"]) == 23 and len(rows["cls"]) == 24
    html = Path(__file__).with_name("geometry.html.in").read_text("utf8")
    assert html.count("@@DATA@@") == 1
    dst = DIR.parent / "geometry.html"
    dst.write_text(
        html.replace(
            "@@DATA@@", json.dumps(rows, allow_nan=False, separators=(",", ":"))
        ),
        encoding="utf8",
        newline="\n",
    )
    print("Verified 47 stages", dst.name, dst.stat().st_size)


if __name__ == "__main__":
    render()

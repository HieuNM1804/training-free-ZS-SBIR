"""Summarize the pre-specified visual candidates. Diagnostic controls are not eligible."""

import numpy as np

from experiments.ext1_visual_error_audit.details import ci, cluster, load
from experiments.ext1_visual_error_audit.gap_report import save
from experiments.ext1_visual_error_audit.transfer_report import verify_order
from experiments.ext1_visual_error_audit.trial_report import TRIALS


def report():
    z, m = load("zero")
    hist, _ = load("recorded")
    verify_order(z, hist)
    by_trial = {}
    for name in TRIALS:
        a, meta = load("mvp-" + name)
        verify_order(z, a)
        assert meta["inputs"] == m["tensors"] and meta["seen"] == 0
        by_trial[name] = a["ap_p"].astype(float)
    for tag, key in (
        ("csa", "preserve"),
        ("gmp", "weighted"),
        ("dc", "sketch"),
        ("kv", "01"),
        ("writer", "writer"),
        ("angular", "angular"),
    ):
        a, meta = load(tag + "-transfer")
        verify_order(z, a)
        assert meta["seen"] == 0 and meta["coverage"] == m["coverage"]
        assert {v["role"]: v["reference"] for v in meta["inputs"]} == m["tensors"]
        by_trial[tag] = a[key][:, :2].astype(float)
    a, meta = load("bilinear-transfer")
    verify_order(z, a)
    assert meta["seen"] == 0 and meta["coverage"] == m["coverage"]
    assert {k: v["input"] for k, v in meta["inputs"].items()} == m["tensors"]
    by_trial["bilinear"] = a["sketch"][:, :2].astype(float)
    a, meta = load("routed-transfer")
    verify_order(z, a)
    assert meta["seen"] == 0 and meta["coverage"] == m["coverage"]
    assert {v["role"]: v["reference"] for v in meta["inputs"]} == m["tensors"]
    by_trial["routed"] = a["routed"][:, :2].astype(float)
    a, meta = load("correspondence-transfer")
    verify_order(z, a)
    assert meta["seen"] == 0 and meta["coverage"] == m["coverage"]
    assert {v["role"]: v["reference"] for v in meta["inputs"]} == m["tensors"]
    by_trial["correspondence"] = a["shared"][:, :2].astype(float)
    a, meta = load("bypass-transfer")
    verify_order(z, a)
    assert meta["seen"] == 0 and meta["coverage"] == m["coverage"]
    assert {v["role"]: v["reference"] for v in meta["inputs"]} == m["tensors"]
    by_trial["bypass"] = a["01"][:, :2].astype(float)
    a, meta = load("paths-transfer")
    verify_order(z, a)
    assert meta["seen"] == 0 and meta["coverage"] == m["coverage"]
    assert {v["role"]: v["reference"] for v in meta["inputs"]} == m["tensors"]
    by_trial["paths"] = a["01"][:, :2].astype(float)
    a, meta = load("affine-base")
    verify_order(z, a)
    assert meta["seen"] == 0 and meta["coverage"] == m["coverage"]
    assert {v["role"]: v["reference"] for v in meta["inputs"]} == m["tensors"]
    assert ["plane", "plane", "plane"] in meta["pairs"]
    by_trial["affine"] = a["plane"][:, :2].astype(float)
    a, meta = load("repel-base")
    verify_order(z, a)
    assert meta["seen"] == 0 and meta["coverage"] == m["coverage"]
    assert {v["role"]: v["reference"] for v in meta["inputs"]} == m["tensors"]
    assert ["repel", "repel", "repel"] in meta["pairs"]
    by_trial["repel"] = a["repel"][:, :2].astype(float)
    refs = {"fixed": z["ap_p"], "recorded": hist["ap_p"], "shift": by_trial["shift"]}
    rows = []
    for name, score in by_trial.items():
        diffs = np.stack([100 * (score[:, 0] - r[:, 0]) for r in refs.values()], axis=1)
        bounds = ci(cluster(diffs, z["class_id"]))
        metrics = (100 * score).mean(0)
        passed = metrics[0] >= 71.39 and np.min(bounds[:2, 0]) > 0
        row = [
            name,
            *metrics,
            *np.column_stack((diffs.mean(0), bounds)).flatten(),
            int(passed),
        ]
        rows.append(row)
        if name == "dc":
            print("DC vs shift", np.array(row[-4:-1]).round(6))
    assert len(rows) == 19
    columns = "trial mAP P100 delta_zero low_zero high_zero delta_recorded low_recorded high_recorded delta_shift low_shift high_shift passed_primary"
    assert [r[0] for r in rows[8:]] == [
        "dc",
        "kv",
        "writer",
        "angular",
        "bilinear",
        "routed",
        "correspondence",
        "bypass",
        "paths",
        "affine",
        "repel",
    ]
    for n in range(9, len(rows) + 1):
        save(f"candidates-{n:02d}", columns, rows[:n])
    print("candidates", len(rows), "passes", sum(r[-1] for r in rows))


if __name__ == "__main__":
    report()

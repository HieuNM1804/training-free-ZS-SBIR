"""Two pathways, one modality at a time, with a single predeclared candidate."""

import numpy as np

from experiments.ext1_visual_error_audit.bypass_report import collect as prior
from experiments.ext1_visual_error_audit.details import (
    DIR,
    ROOT,
    ci,
    cluster,
    load,
    sha,
)
from experiments.ext1_visual_error_audit.direction_report import (
    BASE,
    interval,
    resample,
    verify_order,
)
from experiments.ext1_visual_error_audit.gap_report import save

BRANCH = "research/attention-write-or-control"
KEYS = ["00", "01", "10", "11"]


def collect():
    z, zm = load("zero")
    reference, labels = prior()
    _, bm = load("bypass-base")
    np.testing.assert_array_equal(labels, z["class_id"])
    outcomes = {}
    inputs = []
    for group, role in (("transfer", "photo"), ("base", "sketch")):
        a, m = load("paths-" + group)
        verify_order(z, a)
        assert (
            m["branch"] == BRANCH and m["base_commit"] == BASE and m["group"] == group
        )
        assert m["seen"] == 0 and m["seed"] == 42 and m["gpu"] == "Tesla T4"
        assert m["coverage"] == zm["coverage"] and m["checkpoint"] == zm["checkpoint"]
        assert m["pairs"] == [
            [k, "11", k] if role == "photo" else [k, k, "11"] for k in KEYS
        ]
        assert m["columns"] == ["ap", "p100", "ahead", "tie", "cosine"]
        inputs.append(m["inputs"])
        for log, prev in zip(m["inputs"], bm["inputs"], strict=True):
            assert log["branch"] == BRANCH and log["base_commit"] == BASE
            assert (
                log["reference"] == prev["reference"]
                and log["original"] == prev["original"]
            )
            assert (
                log["n"] == prev["n"]
                and log["role"] == prev["role"]
                and log["prior"] == prev["sha256"]
            )
            assert log["source"] == sha(
                ROOT / "experiments/ext1_visual_error_audit/mvp/paths.py"
            )
            assert log["plan"] == sha(DIR.parent / "paths-protocol.md")
            assert log["errors"] == {"00": 0.0, "11": 0.0}
            assert len(log["changes"]) == 8 and np.min(log["changes"]) >= 0
        np.testing.assert_array_equal(a["11"], reference["11"])
        np.testing.assert_array_equal(a["00"], reference[role])
        for k in KEYS:
            scores = a[k].astype(float)
            assert (
                scores.shape == (14179, 5)
                and scores[:, :2].min() >= 0
                and scores[:, :2].max() <= 1.00001
            )
            assert (
                scores[:, 2].min() >= 0
                and scores[:, 3].min() >= 1
                and scores[:, 2:4].sum(1).max() <= 17100
            )
            outcomes[role + "_" + k] = 100 * np.column_stack(
                [scores[:, :2], np.clip((10.0 - scores[:, 2]) / scores[:, 3], 0, 1)]
            )
    assert inputs[0] == inputs[1]
    features = []
    for v in inputs[0]:
        features.append([v["role"], *v["changes"]])
        print(v["role"], np.round(v["changes"], 7))
    save(
        "paths-features",
        "side in_interaction in_direct in_mlp in_net out_interaction out_direct out_mlp out_net",
        features,
    )
    for name in ("recorded", "b1"):
        outcomes[name] = 100 * reference[name][:, :2]
    return outcomes, labels


def report():
    out, labels = collect()
    means = []
    for k, v in out.items():
        print(k, v.mean(0).round(6))
        means.append([k, *v.mean(0), *([""] if v.shape[1] == 2 else [])])
    save("paths", "corner mAP P100 source10", means)
    table = []
    gains = {}
    changes = {}
    for side in ("photo", "sketch"):
        original, mediated, direct, full = [out[side + "_" + k] for k in KEYS]
        d = (direct - original + full - mediated) / 2
        c = (mediated - original + full - direct) / 2
        gains[side + "_direct"] = d
        gains[side + "_mlp"] = c
        np.testing.assert_allclose(d + c, full - original, rtol=0, atol=1e-11)
        changes[side + "_interaction"] = full - mediated - direct + original
        changes[side + "_01_vs_11"] = mediated - full
        changes[side + "_01_vs_00"] = mediated - original
        changes[side + "_10_vs_11"] = direct - full
    for k in ("direct", "mlp"):
        gains[k + "_sketch_minus_photo"] = gains["sketch_" + k] - gains["photo_" + k]
    for k in ("recorded", "b1"):
        changes["photo_01_vs_" + k] = out["photo_01"][:, :2] - out[k]
    w = np.vstack(
        [
            np.ones(25, dtype=int),
            np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=50000),
        ]
    )
    for k, v in gains.items():
        est = resample(v, labels, np.ones(len(labels)), w)
        ci6 = interval(est, 6)
        print(k, np.round([est[0, 0], *ci6[0]], 6))
        for i, metric in enumerate(["mAP", "P100", "source10"]):
            table.append([k, metric, est[0, i], *ci6[i]])
    save("paths-contributions", "path metric mean low_bonf6 high_bonf6", table)
    tested = []
    limits = {}
    for k, v in changes.items():
        bounds = ci(cluster(v, labels))
        limits[k] = bounds[0, 0]
        print(k, np.round([v[:, 0].mean(), *bounds[0]], 6))
        for i, metric in enumerate(["mAP", "P100", "source10"][: v.shape[1]]):
            tested.append([k, metric, v[:, i].mean(), *bounds[i]])
    save("paths-contrasts", "effect metric delta low high", tested)
    keep = (
        out["photo_01"][:, 0].mean() >= 71.39
        and min(limits["photo_01_vs_" + k] for k in ("11", "00", "recorded")) > 0
    )
    print("keep", keep)
    return keep


if __name__ == "__main__":
    report()

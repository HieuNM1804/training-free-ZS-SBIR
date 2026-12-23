"""Check gallery rank changes against archived AP and evaluate direction conflicts."""

import numpy as np

from experiments.ext1_visual_error_audit.affine_report import BRANCH
from experiments.ext1_visual_error_audit.details import load
from experiments.ext1_visual_error_audit.direction_report import BASE, verify_order
from experiments.ext1_visual_error_audit.gain_report import GROUPS
from experiments.ext1_visual_error_audit.gap_report import save


def ratio(cost, conflict):
    c, n = cost.sum(axis=(0, 1))[3:]
    a, b = conflict.sum(axis=(0, 1))
    assert c > 0 and n > 0
    r = 100 * np.array([a / c, b / (c + n)])
    assert np.all((r >= 0) & (r <= 50.000001))
    return r


def report():
    z, zm = load("zero")
    b, _ = load("broadcast-base")
    bb, _ = load("broadcast-bias-base")
    proj, _ = load("affine-transfer")
    cross, _ = load("broadcast-joint-base")
    other, _ = load("broadcast-joint-transfer")
    targets = {
        "uniform": {
            "plane": proj["sketch"],
            "100": cross["off11"],
            "B00": other["off01"],
        },
        "original": {
            "B11": bb["B11"],
            "111": b["111"],
            "000": b["000"],
            "B00": bb["B00"],
        },
    }
    rows = []
    jack = []
    parts = []
    max_err = 0
    cls = z["class_id"]
    for role, cases in GROUPS.items():
        _, gm = load("gain-" + role)
        a, m = load("reversals-" + role)
        assert m["checked_tiles"] == [[16, 64], [8, 128]]
        verify_order(z, a)
        assert (
            m["branch"] == BRANCH
            and m["base_commit"] == BASE
            and m["role"] == role
            and m["split"] == "sketchy_1"
        )
        assert m["seen"] == 0 and m["seed"] == 42 and m["gpu"] == "Tesla T4"
        assert m["coverage"] == zm["coverage"] and m["checkpoint"] == zm["checkpoint"]
        assert (
            m["inputs"] == gm["inputs"]
            and m["order"] == cases
            and m["gallery"] == gm["gallery"]
        )
        assert m["keys"] == list(targets[role])
        assert a["checks"].shape == (2, 3) and a["checks"].max() <= 1e-12
        ap = {}
        for k, key in enumerate(m["keys"]):
            expected = targets[role][key]
            ap[key] = a["ap"][k]
            np.testing.assert_allclose(
                a["source_score"][k], expected[:, 4], atol=1e-6, rtol=0
            )
            np.testing.assert_allclose(ap[key], expected[:, 0], atol=1e-6, rtol=0)
            max_err = max(max_err, np.max(np.abs(ap[key] - expected[:, 0])))
        for i, (name, first, last) in enumerate(cases):
            cost = a["costs"][i]
            conflict = a["conflict"][i]
            assert cost.shape == (25, 25, 5) and conflict.shape == (25, 25, 2)
            assert np.isfinite(cost).all() and np.isfinite(conflict).all()
            assert np.all(cost[np.arange(25), np.arange(25)] == 0) and np.all(
                conflict[np.triu_indices(25)] == 0
            )
            assert np.all(cost[..., 3:] <= cost[..., :2] + 1e-10) and np.all(
                cost[..., 3:] >= 0
            )
            assert np.all(conflict >= 0)
            for j in range(25):
                for k in range(j):
                    ca, na = cost[j, k, 3:]
                    cb, nb = cost[k, j, 3:]
                    assert conflict[j, k, 0] <= min(ca, cb) + 1e-10
                    assert conflict[j, k, 1] <= min(ca + nb, cb + na) + 1e-10
            diff = ap[last] - ap[first]
            expected = np.bincount(cls, weights=diff, minlength=25)
            actual = cost.sum(1)[:, :3] @ np.array([1.0, -1.0, 1.0])
            np.testing.assert_allclose(expected, actual, atol=1e-8, rtol=0)
            total = 100 * cost.sum(axis=(0, 1)) / len(cls)
            c, n, p, s, t = total
            np.testing.assert_allclose(c - n + p, 100 * diff.mean(), atol=1e-8, rtol=0)
            vals = ratio(cost, conflict)
            loo = []
            for j in range(25):
                mask = np.arange(25) != j
                r = ratio(cost[mask][:, mask], conflict[mask][:, mask])
                jack.append([name, j, *r])
                loo.append(r)
            score = [name, 100 * diff.mean(), c, n, p, s, t, c + n - s - t]
            parts.append(score)
            rows.append(
                [
                    name,
                    *np.column_stack(
                        [vals, np.min(loo, axis=0), np.max(loo, axis=0)]
                    ).flatten(),
                ]
            )
            print(
                name,
                "cost",
                np.array(score[1:]).round(6),
                "bound",
                np.array(rows[-1][1:]).round(6),
            )
    print("max AP error", max_err)
    save(
        "flips-costs",
        "contrast delta_mAP corrected created persistent strict_corrected strict_created ties",
        parts,
    )
    save(
        "flips",
        "contrast correction low_omit high_omit all low_all_omit high_all_omit",
        rows,
    )
    save("flips-omit", "contrast omitted correction all", jack)
    return rows, parts


if __name__ == "__main__":
    report()

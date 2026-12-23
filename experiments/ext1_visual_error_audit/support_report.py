"""Estimate point-matched contrasts by anchor and class, with fixed-source checks."""

import numpy as np

from experiments.ext1_visual_error_audit.details import load
from experiments.ext1_visual_error_audit.gap_report import save
from experiments.ext1_visual_error_audit.transfer_report import BASE

ROLES = ("sketch", "photo")
WIDTHS = ("primary", "tight", "bracket")
METRICS = ("support", "opposition")


def read(role):
    a, m = load("support-" + role)
    z, b = load("zero")
    for k in ("class_id", "photo_class", "source_id"):
        np.testing.assert_array_equal(a[k], z[k])
    assert m["branch"] == "research/score-matched-patch-support"
    assert m["seen"] == 0 and m["seed"] == 42 and m["base_commit"] == BASE
    assert m["role"] == role and m["peak"] < 2e-6 and m["gpu"] == "Tesla T4"
    assert m["checkpoint"] == b["checkpoint"] and m["coverage"] == b["coverage"]
    assert m["inputs"] == b["tensors"] and m["cache"]["input"] == b["tensors"][role]
    assert m["borders"] == [0.001, 0.0001, 2.0]
    cols = [
        "matched",
        "sources",
        "error",
        "distance",
        "support",
        "support_control",
        "support_win",
        "support_lo",
        "support_hi",
        "opposition",
        "opposition_control",
        "opposition_win",
        "opposition_lo",
        "opposition_hi",
    ]
    assert m["columns"] == cols + ["balanced_" + k for k in cols[2:]]
    t = a["table"].astype(float)
    sk = role == "sketch"
    cls = z["class_id"] if sk else z["photo_class"]
    partners = z["photo_class"] if sk else z["class_id"]
    n = np.bincount(partners)[cls]
    assert t.shape == (len(cls), 3, len(m["columns"])) and np.isfinite(t).all()
    assert (t >= 0).all() and (n[:, None] >= t[:, :, 0]).all()
    assert (t[:, :, 0] >= t[:, :, 1]).all() and np.all(
        np.diff(t[:, [1, 0, 2], 0], axis=1) >= 0
    )
    assert not t[t[:, :, 0] == 0].any()
    assert (t[:, :, :2] == np.rint(t[:, :, :2])).all()
    if sk:
        np.testing.assert_array_equal(t[:, :, 0], t[:, :, 1])
        np.testing.assert_array_equal(t[:, :, 2:14], t[:, :, 14:])
    for start in (2, 14):
        assert t[:, :, start].max() <= 1e-12
        assert np.all(t[:, :, start + 1] <= np.array(m["borders"])[None, :] + 1e-8)
        assert t[:, :, start + 2 : start + 4].max() < 49.001
        for j in (start + 4, start + 9):
            assert t[:, :, j : j + 3].max() <= 1
            np.testing.assert_allclose(
                t[:, :, j], t[:, :, j + 1 : j + 3].mean(axis=2), atol=1e-7
            )
    print(role, "max error", m["peak"], "matched", t[:, :, 0].sum(0), "of", n.sum())
    return cls, n, z["source_id"], t


def per_class(x, c, w):
    mass = np.bincount(c, w, minlength=25)
    assert mass.shape == (25,) and min(mass) > 0
    out = np.zeros((25, x.shape[1]))
    np.add.at(out, c, x * w[:, None])
    return out / mass[:, None]


def report():
    rng = np.random.default_rng(42)
    draws = rng.multinomial(25, np.ones(25) / 25, size=50000) / 25
    contrasts = []
    coverage = []
    classes = []
    directions = {}
    for role in ROLES:
        cls, n, src, table = read(role)
        for j, width in enumerate(WIDTHS):
            ok = table[:, j, 0] > 0
            total = int(table[:, j, 0].sum())
            coverage.append(
                [
                    role,
                    width,
                    ok.sum(),
                    len(ok),
                    total,
                    n.sum(),
                    100 * ok.mean(),
                    100 * total / n.sum(),
                    table[ok, j, 3].mean(),
                ]
            )
            c = cls[ok]
            for balance in (False, True):
                start = 14 if balance else 2
                w = np.ones(len(c))
                if balance and role == "sketch":
                    w = 1 / np.bincount(src[ok])[src[ok]]
                by = per_class(table[ok, j, start : start + 12], c, w)
                for h, name in enumerate(METRICS):
                    v = by[:, 2 + 5 * h : 7 + 5 * h]
                    mean = v.mean(0)
                    direction = 1 if h == 0 else -1
                    diff = (v[:, 0] - v[:, 1]) * direction
                    bounds = np.quantile(
                        100 * (draws @ v[:, 2]), [0.025 / 4, 1 - 0.025 / 4]
                    )
                    ci = np.quantile(draws @ diff, [0.025, 0.975])
                    dots = 100 * mean[2]
                    key = (role, name)
                    tag = "source" if balance else "row"
                    contrasts.append(
                        [
                            role,
                            width,
                            tag,
                            name,
                            mean[0],
                            mean[1],
                            diff.mean(),
                            *ci,
                            dots,
                            *bounds,
                            100 * mean[3],
                            100 * mean[4],
                            np.sum(v[:, 2] > 0.5),
                        ]
                    )
                    directions.setdefault(key, []).append([dots, *bounds, diff.mean()])
                    if j == 0 and not balance:
                        print(
                            role,
                            name,
                            np.round(
                                [
                                    mean[0],
                                    mean[1],
                                    diff.mean(),
                                    *ci,
                                    dots,
                                    *bounds,
                                    100 * mean[3],
                                    100 * mean[4],
                                ],
                                6,
                            ),
                        )
                        for label, z in enumerate(v):
                            classes.append(
                                [
                                    role,
                                    label,
                                    name,
                                    z[0],
                                    z[1],
                                    diff[label],
                                    100 * z[2],
                                    100 * z[3],
                                    100 * z[4],
                                ]
                            )

    save(
        "support",
        "fixed match weight metric true_value control oriented_difference low high wins_percent low_bonf4 high_bonf4 win_lower_score win_higher_score classes_above_50",
        contrasts,
    )
    save(
        "support-coverage",
        "fixed match anchors all_anchors pairs same_class_pairs anchor_percent pair_percent avg_max_gap",
        coverage,
    )
    save(
        "support-classes",
        "fixed class_id metric true_value control oriented_difference wins_percent win_lower_score win_higher_score",
        classes,
    )
    active = []
    for k, rows in directions.items():
        a = np.array(rows)
        win, lo, hi, delta = a[0]
        side = np.sign(win - 50)
        stable = np.all((a[:, 0] - 50) * side > 0) and np.all(a[:, 3] * side > 0)
        useful = abs(win - 50) >= 5 and (lo > 50 or hi < 50) and stable
        print(k, np.round(a[:, 0], 3), stable, useful)
        if useful:
            active.append((*k, "direct" if delta > 0 else "opposite"))
    print("qualified", active)
    return active


if __name__ == "__main__":
    report()

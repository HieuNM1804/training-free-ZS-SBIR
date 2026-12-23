"""Count exposure and compare per-pair rates. Never change a score."""

import numpy as np

from experiments.ext1_visual_error_audit.details import ci, cluster, load
from experiments.ext1_visual_error_audit.gap_report import save


def report():
    a, m = load("loss-change")
    z, zm = load("selection-writer")
    assert m["selection"] == zm["sha256"] and m["seen"] == 0
    for k in ("class_id", "source_id", "photo_class"):
        np.testing.assert_array_equal(a[k], z[k])
    raw = a["pair"]
    possible = raw[:, 0, :, 0]
    np.testing.assert_array_equal(possible, raw[:, 1, :, 0])
    n = possible.sum(1, keepdims=True)
    exposure = possible / n
    # Normalize pair counts by each query's total possible count before class resampling.
    rev = raw[:, :, :, 1].transpose(0, 2, 1) / n[:, :, None]
    loss = raw[:, :, :, 2].transpose(0, 2, 1)
    rows = []
    labels = a["class_id"]
    p = exposure[:, 2:].sum(1)
    expected = (
        z["match"][:, 1] * (np.bincount(a["photo_class"])[labels] - 1)
        + z["match"][:, 0]
    ) / np.bincount(a["photo_class"])[labels]
    np.testing.assert_allclose(p, expected, atol=1e-12, rtol=0)
    summaries = {}
    for key, ix in [
        ("other_positive", [0, 1]),
        ("matching_positive", [2, 3]),
        ("neither", [0]),
        ("negative_only", [1]),
        ("positive_only", [2]),
        ("both", [3]),
    ]:
        values = np.column_stack(
            (exposure[:, ix].sum(1), rev[:, ix].sum(1), loss[:, ix].sum(1))
        )
        b = np.vstack([values.mean(0), cluster(values, labels)])
        assert b[:, 0].min() > 0
        rates = b[:, 1:3] / b[:, :1]
        gap = rates[:, 1] - rates[:, 0]
        burden = (b[:, 4] - b[:, 3]) / b[:, 0]
        metrics = np.column_stack((b[:, 0], rates, gap, burden)) * 100
        summaries[key] = metrics
        for name, v, bounds in zip(
            (
                "share_pairs",
                "fixed_inv",
                "writer_inv",
                "change_inv",
                "change_cost_per_share",
            ),
            metrics[0],
            ci(metrics[1:]),
            strict=True,
        ):
            rows.append([key, name, v, *bounds])
        print(key, metrics[0].round(4))
    d = summaries["other_positive"] - summaries["matching_positive"]
    for j, key in enumerate(["change_inv", "change_cost_per_share"], start=3):
        bound = ci(d[1:, j : j + 1])[0]
        print(key, d[0, j], bound)
        rows.append(["other_minus_matching", key, d[0, j], *bound])
    save("pair-exposure", "group quantity estimate low high", rows)
    x = raw[:, 1, :, 2] - raw[:, 0, :, 2]
    v = np.column_stack((x[:, :2].sum(1), x.sum(1)))
    r = np.vstack([v.mean(0), cluster(v, labels)])
    assert r[:, 1].min() > 0
    share = 100 * r[:, 0] / r[:, 1]
    print("fraction of additional loss", share[0], ci(share[1:, None])[0])

    before, _ = load("writer-base")
    after, _ = load("writer-transfer")
    np.testing.assert_allclose(
        1 - a["loss"][:, 0], before["fixed"][:, 0], rtol=0, atol=1e-6
    )
    np.testing.assert_allclose(
        1 - a["loss"][:, 1], after["writer"][:, 0], rtol=0, atol=1e-6
    )
    dm = (z["new_cos"][:, 1] - z["new_cos"][:, 2]) - (
        z["fixed_cos"][:, 1] - z["fixed_cos"][:, 2]
    )
    da = after["writer"][:, 0].astype(float) - before["fixed"][:, 0]
    signs = []
    for description, ma, ap in (
        ("margin_up_AP_down", dm > 0, da < 0),
        ("margin_up_AP_up", dm > 0, da > 0),
        ("margin_down_AP_down", dm < 0, da < 0),
        ("margin_down_AP_up", dm < 0, da > 0),
        ("zero_change", (dm == 0) | (da == 0), np.ones(len(dm), dtype=bool)),
    ):
        flag = ma & ap
        total = 100 * flag.mean()
        lo, hi = ci(cluster(flag[:, None].astype(float) * 100, labels))[0]
        signs.append(
            [
                description,
                int(flag.sum()),
                total,
                lo,
                hi,
                100 * da[flag].sum() / len(da),
            ]
        )
    assert sum(r[1] for r in signs) == len(dm)
    np.testing.assert_allclose(sum(r[-1] for r in signs), da.mean() * 100, atol=1e-10)
    print("margin up, AP down", np.round(signs[0][1:], 5))
    save("margin-signs", "case count pct low high overall_AP_change", signs)


if __name__ == "__main__":
    report()

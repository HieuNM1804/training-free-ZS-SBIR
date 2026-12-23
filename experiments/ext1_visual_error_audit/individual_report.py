"""Check source splits and recover both reference bounds before computing paired contrasts."""

import numpy as np

from experiments.ext1_visual_error_audit.details import load
from experiments.ext1_visual_error_audit.direction_report import (
    BASE,
    interval,
    verify_order,
)
from experiments.ext1_visual_error_audit.gap_report import save
from experiments.ext1_visual_error_audit.response_report import mid


def collect():
    z, base = load("zero")
    raw, ref = load("burden-cost")
    controls, pm = load("response-linear")
    x = controls["stats"]
    out = {}
    for key in ("sketch", "source"):
        a, m = load("individual-" + key)
        verify_order(z, a)
        assert (
            m["branch"] == "research/individual-order-transfer"
            and m["base_commit"] == BASE
            and m["role"] == key
        )
        assert m["seed"] == 42 and m["seen"] == 0 and m["gpu"] == "Tesla T4"
        assert (
            m["inputs"] == base["tensors"]
            and m["coverage"] == base["coverage"]
            and m["checkpoint"] == base["checkpoint"]
        )
        assert m["aux"] == {
            "burden-cost": ref["sha256"],
            "response-linear": pm["sha256"],
        }
        assert m["keys"] == ["individual", "average", "cost", "static", "bound"] and m[
            "metrics"
        ] == ["weighted", "ordinal", "demeaned"]
        np.testing.assert_array_equal(a["fold"], raw["fold"])
        s = a["values"]
        assert (
            s.shape == (25, 2, 5, 3)
            and abs(s).max() <= 1.0000001
            and np.isfinite(s).all()
        )
        gl = z["photo_class"]
        left, right, label = a["pairs"]
        assert len(left) == 62261 and np.all(left < right)
        np.testing.assert_array_equal(gl[left], label)
        np.testing.assert_array_equal(gl[right], label)
        assert len(np.unique(left * 17100 + right)) == len(left)
        for k in range(25):
            selected = label == k
            ids = np.flatnonzero(gl == k)
            i, j = np.searchsorted(ids, [left[selected], right[selected]])
            bins = np.column_stack([np.floor(10 * mid(x[ids, c])) for c in (2, 3)])
            np.testing.assert_array_equal(bins[i], bins[j])
        np.testing.assert_allclose(s[:, :, 3, 2], 0, atol=1e-10)
        out[key] = s.mean(1)
    np.testing.assert_allclose(out["sketch"][:, 2:], out["source"][:, 2:], atol=1e-11)
    np.testing.assert_allclose(
        out["sketch"].mean(0)[[2, 3, 4], :2],
        [
            [0.9747609080, 0.7626224914],
            [0.7667854395, 0.4962560356],
            [0.7702432804, 0.5614010076],
        ],
        atol=1e-9,
        rtol=0,
    )
    return out


def report():
    s = collect()
    q, t = s["sketch"], s["source"]
    table = {
        "sketch": q[:, 0],
        "source": t[:, 0],
        "average_sketch": q[:, 1],
        "average_source": t[:, 1],
        "cost": q[:, 2],
        "static": q[:, 3],
        "bound": q[:, 4],
    }
    rows = []
    for k, v in table.items():
        rows.append([k, *v.mean(0)])
        print(k, v.mean(0).round(6))
    save("individual", "source weighted ordinal demeaned", rows)
    tests = np.column_stack(
        [
            q[:, 0, 0] - q[:, 4, 0],
            q[:, 0, 0] - t[:, 0, 0],
            q[:, 1, 0] - q[:, 0, 0],
            q[:, 2, 0] - q[:, 1, 0],
            q[:, 0, 2] - t[:, 0, 2],
        ]
    )
    w = (
        np.vstack(
            [
                np.ones(25, dtype=int),
                np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=50000),
            ]
        )
        / 25
    )
    sample = w @ tests
    ci = interval(sample, 5)
    result = []
    for i, name in enumerate(
        (
            "sketch_minus_bound",
            "sketch_minus_source",
            "mean_minus_individual",
            "cost_minus_mean",
            "conditional_sketch_minus_source",
        )
    ):
        result.append([name, sample[0, i], *ci[i]])
        print(name, np.round(result[-1][1:], 6))
    save("individual-tests", "contrast mean low_bonf5 high_bonf5", result)
    return result


if __name__ == "__main__":
    report()

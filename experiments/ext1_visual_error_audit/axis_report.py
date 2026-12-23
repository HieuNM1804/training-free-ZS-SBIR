"""Weighted cosine shares on the untouched fixed-prefix ranking."""

import numpy as np

from experiments.ext1_visual_error_audit.details import load
from experiments.ext1_visual_error_audit.direction_report import (
    BASE,
    interval,
    verify_order,
)
from experiments.ext1_visual_error_audit.gap_report import save


def collect():
    z, b = load("zero")
    ref, _ = load("burden-cost")
    out = {}
    for key in ("hadamard", "haar"):
        a, m = load("axis-" + key)
        _, control = load("coordinates-" + key)
        verify_order(z, a)
        assert (
            m["role"] == key
            and m["seed"] == 42
            and m["seen"] == 0
            and m["gpu"] == "Tesla T4"
        )
        assert m["branch"] == "research/axis-burden-audit" and m["base_commit"] == BASE
        assert (
            m["checkpoint"] == b["checkpoint"]
            and m["coverage"] == b["coverage"]
            and m["inputs"] == b["tensors"]
        )
        assert (
            m["cache"]["input"] == b["tensors"]["sketch"]
            and m["basis_sha"] == control["basis_sha"]
        )
        assert m["columns"] == ["total", "query", "gallery", "projection"] and m[
            "metric"
        ] == ["margin", "harm"]
        v = a["values"]
        assert v.shape == (14179, 2, 2, 4) and np.isfinite(v).all()
        np.testing.assert_allclose(a["cost"], ref["totals"][:, 0], rtol=0, atol=1e-10)
        np.testing.assert_allclose(v[:, :, 0, 0], v[:, :, 1, 0], rtol=0, atol=1e-10)
        if "native" in out:
            np.testing.assert_allclose(out["native"], v[:, :, 0], rtol=0, atol=1e-10)
        out["native"] = v[:, :, 0]
        out[key] = v[:, :, 1]
    return out, z["class_id"]


def report():
    x, c = collect()
    n = np.vstack(
        [
            np.ones(25, dtype=int),
            np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=50000),
        ]
    )
    signal = {}
    shares = []
    names = ["query", "gallery", "projection"]
    for key, v in x.items():
        agg = np.zeros((25, 8))
        np.add.at(agg, c, v.reshape(len(c), 8))
        y = (n @ agg).reshape(len(n), 2, 4)
        assert y[:, :, 0].min() > 0
        ratio = y[:, :, 1:] / y[:, :, :1]
        signal[key] = ratio[:, 1] - ratio[:, 0]
        print(key, "raw", y[0, :, 0] / len(c))
        for i, name in enumerate(names):
            shares.append([key, name, *ratio[0, :, i], signal[key][0, i]])
            print(name, np.round(shares[-1][2:], 6))
    save("axis", "basis measure margin_share error_share difference", shares)
    tests = []
    signs = []
    for i, name in enumerate(names):
        fields = np.column_stack(
            [
                signal["native"][:, i],
                (signal["native"] - signal["hadamard"])[:, i],
                (signal["native"] - signal["haar"])[:, i],
            ]
        )
        bounds = interval(fields, 9)
        signs.append(int((bounds[:, 0] > 0).all()) - int((bounds[:, 1] < 0).all()))
        for j, against in enumerate(("zero", "hadamard", "haar")):
            tests.append([name, against, fields[0, j], *bounds[j]])
            print(name, against, np.round(tests[-1][2:], 6))
    print("signs", signs)
    save("axis-contrasts", "measure against estimate low_bonf9 high_bonf9", tests)
    return signs


if __name__ == "__main__":
    report()

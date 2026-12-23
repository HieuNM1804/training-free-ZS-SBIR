"""Compare class-centered transfer of the two token types across five maps."""

import numpy as np

from experiments.ext1_visual_error_audit import canvas_report as pad
from experiments.ext1_visual_error_audit.details import load
from experiments.ext1_visual_error_audit.direction_report import (
    BASE,
    interval,
    verify_order,
)
from experiments.ext1_visual_error_audit.gap_report import save

BRANCH = "research/cls-patch-sign-origin"
NAMES = ["X", "D", "H", "V", "T"]


def collect():
    old = pad.collect()
    data = {}
    for role in ("sketch", "photo"):
        a, m = load("sign-" + role)
        _, cm = load("canvas-" + role)
        x = old[role]
        verify_order(x, a)
        assert (
            m["branch"] == BRANCH and m["base_commit"] == BASE and m["order"] == NAMES
        )
        assert all(
            m[k] == cm[k]
            for k in (
                "role",
                "seed",
                "seen",
                "split",
                "n",
                "reference",
                "individual",
                "coverage",
                "checkpoint",
                "gpu",
            )
        )
        assert m["error"] < 1e-6
        np.testing.assert_array_equal(a["fold"], x["fold"])
        np.testing.assert_allclose(a["all_T"], x["means"][0], atol=1e-10, rtol=0)
        np.testing.assert_allclose(a["all_T2"], x["moments"][0], atol=1e-9, rtol=0)
        if role == "sketch":
            for i, j in ((0, 2), (1, 1)):
                np.testing.assert_allclose(
                    a["means"][:, -1, i], x["means"][j], atol=1e-10, rtol=0
                )
                np.testing.assert_allclose(
                    a["moments"][:, -1, i], x["moments"][j], atol=1e-9, rtol=0
                )
        assert a["means"].shape == (50, 5, 2, 768) and a["moments"].shape == (50, 5, 2)
        assert np.abs(a["raw"]).max() <= 1 and a["raw"].shape == (50, 5)
        data[role] = a
    return data


def report():
    data = collect()
    w = (
        np.vstack(
            [
                np.ones(25, dtype=int),
                np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=50000),
            ]
        )
        / 25
    )
    desc = []
    effects = []
    raw = []
    for role, other in (("sketch", "photo"), ("photo", "sketch")):
        a = data[role]
        b = data[other]
        changes = {}
        cross = {}
        for stage, name in enumerate(NAMES):
            raw.append([role, name, a["raw"][:, stage].mean()])
            for i, j, order in ((0, 1, "CP"), (1, 1, "PP"), (0, 0, "CC"), (1, 0, "PC")):
                halves = []
                for f in (0, 1):
                    x = slice(25 * f, 25 * (f + 1))
                    y = slice(25 * (1 - f), 25 * (2 - f))
                    v = pad.align(
                        w,
                        a["means"][x, stage, i],
                        a["moments"][x, stage, i],
                        b["means"][y, stage, j],
                    )
                    halves.append(v)
                u = (halves[0] + halves[1]) / 2
                cross[name, order] = u
                desc.append([role, name, order, halves[0][0], halves[1][0], u[0]])
            changes[name] = cross[name, "CP"]
            print(
                role,
                name,
                np.round(
                    [
                        raw[-1][-1],
                        *[cross[name, k][0] for k in ("CP", "PP", "CC", "PC")],
                    ],
                    5,
                ),
            )
        for i in range(1, 5):
            changes[NAMES[i] + "_vs_" + NAMES[i - 1]] = (
                changes[NAMES[i]] - changes[NAMES[i - 1]]
            )
        for tag in ("CC", "PP"):
            changes["T_" + tag] = cross["T", tag]
        for key, u in changes.items():
            ci = interval(u[:, None], 22)[0]
            effects.append([role, key, u[0], *ci])
            print(role, key, np.round(effects[-1][2:], 7))
    assert len(effects) == 22
    save("sign", "query stage pair forward reverse estimate", desc)
    save("sign-intervals", "query effect estimate low_bonf22 high_bonf22", effects)
    save("sign-within", "side stage cosine", raw)
    return effects


if __name__ == "__main__":
    report()

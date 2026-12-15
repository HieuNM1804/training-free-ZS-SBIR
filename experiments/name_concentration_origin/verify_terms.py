"""Verify the centered-logit accounting, overlaps with prior pilot and exact order averages."""

import ast

import numpy as np

from experiments.name_concentration_origin.verify_intervene import (
    DIR, ROOT, SPLITS, effect, read, sha, summary, partition)

FACTORS = ("half", "patch", "reflection", "prior")


def check(s):
    f, prior = DIR/f"terms-pilot-{s}.json", DIR/f"intervene-pilot-{s}.json"
    m, old = read(f), read(prior)
    assert m["commit"]=="4738007be54d0c62f24187a2015c9d03f2397280" and m["error"]<1e-5
    assert m["keys"]==[f"part{j:02}" for j in range(16)] and tuple(m["factors"])==FACTORS
    for file in (f, prior):
        assert sha(file.with_suffix(".npz"))==read(file)["npz_sha256"]
    for k in ("split", "phase", "branch", "classes", "panel", "coverage", "seed", "anchors", "queries",
              "device", "photos", "bank", "columns"):
        assert m[k]==old[k]
    code = "experiments/name_concentration_origin/terms.py"
    assert {code, "tf_sbir/name_concentration_terms.py"}.issubset(m["sources"])
    for k, h in m["sources"].items():
        assert h==(old["sources"][k] if k=="checkpoint" else sha(ROOT/k)), k
    tree = ast.parse((ROOT/code).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
             and isinstance(node.targets[0], ast.Name) and node.targets[0].id=="PLAN"]
    assert plan==m["plan"]
    with np.load(f.with_suffix(".npz")) as a, np.load(prior.with_suffix(".npz")) as b:
        for k in ("class_id", "query_index", "source_id"):
            np.testing.assert_array_equal(a[k], b[k])
        q = a["class_id"]
        level, spread, change = a["concentration"], a["spread"], a["contributions"]
        assert level.shape==spread.shape==(len(q), 16) and change.shape==(len(q), 4)
        assert spread.min()>0 and level.min()>=1/601**.5-1e-7 and level.max()<1+1e-7
        np.testing.assert_allclose(spread[:, 1], .5*spread[:, 0], atol=1e-10)
        np.testing.assert_allclose(change.sum(1), spread[:, 15]-spread[:, 0], atol=1e-10)
        print(s, "reconstruction", m["error"], "additive spread", change.mean(0))
        for x in ("00", "15"):
            diff = abs(a["part"+x][:, :2]-b["arm"+x][:, :2])
            print(s, x, "endpoint", diff.mean(0), diff.max(0))
            assert diff.mean(0).max()<2e-5 and diff.max()<.010001
            np.testing.assert_allclose(level[:, int(x)], b["concentration"][:, int(x)], atol=1e-5)
        values = []
        for j, key in enumerate(m["keys"]):
            z = a[key]
            summary(z, m["results"][key])
            np.testing.assert_allclose(z[:, 5].mean(dtype=float), m["results"][key]["win"])
            row = np.column_stack((spread[:, j], level[:, j], z[:, 0], z[:, 1], z[:, 5], z[:, 1]==0))
            print(s, key, "SD A AP P win miss", np.round(row.mean(0)*[1, 100, 100, 100, 100, 100], 6))
            values.append(row)
        rows = np.stack(values)
        phi = partition(rows)
        for name, val in zip(FACTORS, phi, strict=True):
            print(s, name, "SD A AP P win miss", np.round(val.mean(0)*[1, 100, 100, 100, 100, 100], 6))
            print(s, name, "effects", *(effect(val[:, j], q) for j in (1, 2, 4)))
        for name, v in (("half only", rows[1]-rows[0]), ("restore half", rows[15]-rows[14]),
                        ("rest beyond half", rows[15]-rows[1])):
            print(s, name, "AP win miss", *(effect(v[:, j], q) for j in (2, 4, 5)))
        d = rows[15]-rows[0]
        ratios = []
        for name, part, total in (("SD", -change[:, 0], -d[:, 0]), ("A", phi[0, :, 1], d[:, 1]),
                                  ("AP", phi[0, :, 2], d[:, 2])):
            print(s, name, "margin over half", effect(part-.5*total, q, 1 if name=="SD" else 100))
            ratios.append(bool(part.mean()>.5*total.mean()>0))
        return ratios


if __name__=="__main__":
    print("majority on both panels for SD, A and AP", np.all([check(s) for s in SPLITS[:2]], axis=0))

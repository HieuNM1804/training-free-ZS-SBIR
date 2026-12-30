"""Post-hoc paired audit of saved AP. No inference and no rank selection."""

import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
P = HERE.parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--v114", type=Path, default=P.parent / "visual-2/V114/full1")
V = parser.parse_args().v114
rows, checks = [], []


def sha(x):
    return hashlib.sha256(x).hexdigest()


def read(f):
    return json.loads(f.read_bytes())


for i, n in enumerate((14179, 12694)):
    s = i + 1
    root = V / f"split{s}"
    f = root / f"{n}.npz"
    assert sha(f.read_bytes()) == read(f.with_suffix(".json"))["sha"]
    a = np.load(f, allow_pickle=False)
    b = np.load(P / f"P1052/p1052{i}.npz", allow_pickle=False)
    d = P / f"P1054/derived{i}.npz"
    assert sha(d.read_bytes()) == read(d.parent / "sha256.json")[d.name]
    c = np.load(d, allow_pickle=False)
    m = read(P / "P630/expected.json")[i]
    ids = read(root / "check.json")["ids_sha"]
    assert ids == [m["psha"], m["qsha"]] and str(b["sha"]) == m["gallery"]
    assert (
        sha((P / f"P1052/p1052{i}.npz").read_bytes())
        == read(P / "P1054/checks.json")["inputs"][f"../P1052/p1052{i}.npz"]
    )
    assert (
        str(b["code"])
        == "54c0fb8d9163dff68a61ca89f83070e90aa9ef1e548bd7222675d8643a8f3e37"
    )
    y = a["label"]
    assert np.array_equal(a["index"], np.arange(n))
    for other in [b, c]:
        np.testing.assert_array_equal(other["y"], y)
    visual = a["metrics"][:, :, 2 * i].astype(float) * 100
    raw = b["ap"][:, 0, :].astype(float) * 100
    assert a["modes"][:2].tolist() == ["CLIP", "FP"]
    replay = abs(visual[:, 0] - raw[:, 0])
    assert replay.max() < 0.25 and replay.mean() < 0.001
    v10 = visual[:, [17, 1, 2, 5, 18, 21, 22, 23, 24, 7]].max(1)
    t25 = c["oracle25"]
    assert (v10 <= a["bounds"][:, i] * 100 + 0.0001).all()
    z, text = c["z"], raw[:, 23]
    assert (t25 >= np.maximum(z, text) - 0.0001).all()
    scores = dict(
        FP32=visual[:, 1],
        maxV10=v10,
        N49F49=raw[:, 7],
        centered=raw[:, 33],
        cos_prob=raw[:, 34],
        Z=z,
        P376=text,
        maxT25=t25,
    )
    checks.append(
        dict(split=s, raw_max_AP_diff=replay.max(), raw_mean_AP_diff=replay.mean())
    )
    scores["max_FP32_P376"] = np.maximum(visual[:, 1], text)
    scores["max35"] = np.maximum(v10, t25)
    for name, x in scores.items():
        assert (
            x.shape == (n,)
            and np.isfinite(x).all()
            and x.min() >= 0
            and x.max() < 100.001
        )
    for tag, mask in [
        ("all", y >= 0),
        ("v10", v10 < 50),
        ("t25", t25 < 50),
        ("both40", scores["max35"] < 40),
        ("both50", scores["max35"] < 50),
        ("both60", scores["max35"] < 60),
    ]:
        loss = 100 * (100 - text[mask]).sum() / (100 - text).sum()
        for name, x in scores.items():
            rows.append(
                [
                    s,
                    tag,
                    int(mask.sum()),
                    round(loss, 5),
                    name,
                    round(x[mask].mean(), 5),
                    int((x[mask] >= 50).sum()),
                ]
            )
        print(
            s,
            tag,
            mask.sum(),
            round(loss, 2),
            *(round(x[mask].mean(), 2) for x in scores.values()),
        )
    print(list(scores))
with (HERE / "summary.csv").open("w", newline="", encoding="utf8") as h:
    w = csv.writer(h, lineterminator="\n")
    w.writerow("split group n pct_P376_loss method mean_AP n_AP_ge50".split())
    w.writerows(rows)
(HERE / "checks.json").write_bytes((json.dumps(checks, indent=2) + "\n").encode())

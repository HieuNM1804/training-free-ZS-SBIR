"""P1054. Labelled diagnostics on archived per-sketch AP only, never a ranker."""

from pathlib import Path as P
import hashlib, csv, json
import numpy as np


def sha(p):
    return hashlib.sha256(P(p).read_bytes()).hexdigest()


def read(f):
    inputs[f] = sha(f)
    return np.load(f, allow_pickle=False)


def save(f, head, rows):
    with open(f + ".csv", "w", newline="", encoding="utf8") as h:
        w = csv.writer(h, lineterminator="\n")
        w.writerow(head.split())
        w.writerows(rows)


inputs = {}
checks = []
effects = []
classes = []
sets = []
paired = []
for k, C in enumerate([25, 21]):
    ext = k + 1
    a = read(f"../P865/p865b{k}.npz")
    b = read(f"../P1052/p1052{k}.npz")
    c = read(f"../P301/{k}.npz")
    r = read(f"../P1028/p1028{k}.npz")
    s = read(f"../P609/assess609v{k}.npz")
    m = read(f"../P609/score609{k}.npz")
    dd = read(f"../P376/{k}.npz")
    y = a["y"]
    N = len(y)
    src = s["src"]
    meta = json.loads(P("../P630/expected.json").read_text())[k]
    assert (
        all(np.array_equal(o["y"], y) for o in [b, c, r, s, dd])
        and len(np.unique(y)) == C
        and N == meta["nq"]
    )
    assert str(a["gallery"]) == str(b["sha"]) == str(dd["gallery"]) == meta["gallery"]
    assert str(a["model"]) == meta["model"] and int(m["nq"]) == N
    assert all(str(m[t]) == meta[t] for t in ["qsha", "psha"])
    assert (
        inputs[f"../P865/p865b{k}.npz"]
        == json.loads(P("../P865/manifest.json").read_text())["sha"][f"p865b{k}.npz"]
    )
    assert str(a["code"]) == sha("../P865/p865b.py") and str(b["code"]) == sha(
        "../P1052/p1052.py"
    )
    v = a["ap"].astype(float) * 100
    z = v[:, 0]
    d = b["ap"][:, 0, 16:32].astype(float) * 100
    fam = np.column_stack([v[:, :9], d])
    assert fam.shape == (N, 25)
    err = abs(v[:, 9:] - d[:, [3, 15, 7]])
    assert err.mean() < 0.001 and err.max() < 0.3
    assert abs(d[:, 7] - r["out"][:, 3] * 100).max() < 0.001
    assert np.array_equal(dd["w"], c["w"][y])
    raw = json.loads(P(f"../P288/rank288a/{k}/done.json").read_text())
    assert all(raw[t] == meta[t] for t in ("qsha", "gallery", "psha", "model"))
    assert not np.any(
        (c["h"] == dd["w"][:, None]).any(1)
        != ((dd["ranks"][:, 0] > 0) & (dd["ranks"][:, 0] <= 32))
    )
    assert np.array_equal(dd["ranks"][:, 2], r["out"][:, 5])
    assert np.isfinite(fam).all() and fam.min() >= 0 and fam.max() < 100.001
    ix = np.random.default_rng(42).integers(C, size=(10000, C))
    counts = np.bincount(y)
    den = counts[ix].sum(1)

    def stat(x):
        total = np.bincount(y, x)
        return [
            x.mean(),
            *np.percentile(total[ix].sum(1) / den, [2.5, 97.5]),
            sum(total > 0),
        ]

    def contrast(tag, x, ref=z):
        effects.append([ext, tag, x.mean(), ref.mean(), *stat(x - ref)])

    checks.append(
        dict(
            split=ext,
            n=N,
            mean_ap_replay_error=err.mean(),
            max_ap_replay_error=err.max(),
        )
    )
    for name, X in [
        ("Z_sketch3", v[:, :3]),
        ("Z_photo2", v[:, [0, 3]]),
        ("Z6", v[:, :6]),
        ("Z12", v),
        ("drawing16", d),
        ("union25", fam),
    ]:
        idx = np.argmax(X.mean(0))
        fixed = X[:, idx]
        best = X.max(1)
        means = np.stack([np.bincount(y, t) / counts for t in X.T], axis=1)
        cls_idx = means.argmax(1)
        cwise = X[np.arange(N), cls_idx[y]]
        src_id = np.unique(src, return_inverse=True)[1].ravel()
        ns = np.bincount(src_id)
        ny = np.bincount(src_id, weights=y)
        assert (ny[src_id] / ns[src_id] == y).all()
        total = np.stack([np.bincount(src_id, t) for t in X.T], axis=1)
        chosen = total.argmax(1)
        by_src = X[np.arange(N), chosen[src_id]]
        keep = ns[src_id] > 1
        assert (
            fixed.mean()
            <= cwise.mean() + 1e-8
            <= by_src.mean() + 2e-8
            <= best.mean() + 3e-8
        )
        sets.append(
            [
                ext,
                name,
                X.shape[1],
                idx,
                fixed.mean(),
                cwise.mean(),
                by_src.mean(),
                best.mean(),
                (best - z).mean(),
                (80 - z.mean()) / (best - z).mean(),
            ]
        )
        for label, series in [
            ("fixed", fixed),
            ("class", cwise),
            ("source", by_src),
            ("query", best),
        ]:
            contrast(name + "_" + label, series)
        if name == "Z12":
            assert abs(best.mean() - [81.422527, 82.055][k]) < 0.001
        if name == "union25":
            for j in range(C):
                classes.append(
                    [
                        ext,
                        a["classes"][j],
                        counts[j],
                        means[j, 0],
                        idx,
                        means[j, idx],
                        cls_idx[j],
                        means[j].max(),
                        best[y == j].mean(),
                    ]
                )
    assert abs(c["v"][:, 2].astype(float).mean() * 100 - [86.28235, 90.367][k]) < 0.003
    top = c["v"].astype(float) * 100
    assert np.all(top[:, 2] >= top[:, 1] - 0.0001)
    win = np.argmax(fam.mean(0))
    rd = r["out"][:, 5]
    idx = np.arange(N)
    for key, f in [
        ("Z", z),
        ("P376", d[:, 7]),
        ("Z6_best_common_ext1", v[:, 5]),
        ("Z6_best_ext2", v[:, 3]),
        ("DD", d[:, 15]),
        ("best_one_of32", top[:, 2]),
        ("best_one_of512", top[:, 3]),
    ]:
        contrast(key, f)
    for key, g in [
        ("all", idx >= 0),
        ("r>32", rd > 32),
        ("r<=32", (rd <= 32) & (rd > 0)),
        ("missing", rd == 0),
        ("all25below50", best < 50),
        ("all25below20", best < 20),
        ("all25below50_r>32", (best < 50) & (rd > 32)),
        ("other", best >= 50),
    ]:
        assert g.sum() > 0
        for tag, x in [
            ("pick25", best),
            ("keepZ_or_word32", np.maximum(z, top[:, 2])),
            ("keepZ_or_word512", np.maximum(z, top[:, 3])),
            ("one32", top[:, 2]),
            ("one512", top[:, 3]),
            ("pick25_or_1of32", np.maximum(best, top[:, 2])),
            ("increment32", np.maximum(best, top[:, 2])),
            ("increment512", np.maximum(best, top[:, 3])),
        ]:
            ref = best if tag.startswith("increment") else z
            gain = (x - ref) * g
            paired.append(
                [
                    ext,
                    key,
                    tag,
                    g.sum(),
                    g.mean() * 100,
                    ref[g].mean(),
                    x[g].mean(),
                    (x[g] >= 50).mean() * 100,
                    (100 - ref[g]).sum() / N,
                    *stat(gain),
                ]
            )
    for ident, src_values in [
        ("base", fam),
        (
            "replay12",
            np.column_stack([v, d[:, [i for i in range(16) if i not in [3, 15, 7]]]]),
        ),
    ]:
        checks[-1][ident] = src_values.max(1).mean()
    np.savez_compressed(
        f"derived{k}.npz",
        y=y,
        z=z,
        oracle25=best,
        word32=top[:, 2],
        word512=top[:, 3],
        pick=fam.argmax(1),
        rank=rd,
    )
save(
    "choices",
    "ext family variants fixed_idx fixed class_oracle source_oracle query_oracle gain needed_fraction",
    sets,
)
save("class", "ext class n Z global_idx global_ap class_idx class_ap query_ap", classes)
save(
    "groups",
    "ext group option n percent from_ap to_ap hit50_pct loss_contribution gain_contribution lo hi classes_positive",
    paired,
)
save("effects", "ext method mAP ref delta lo hi classes_positive", effects)
P("checks.json").write_text(
    json.dumps(dict(inputs=inputs, checks=checks), indent=2) + "\n"
)

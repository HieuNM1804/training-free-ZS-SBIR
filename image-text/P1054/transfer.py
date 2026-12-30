"""P1054. Cross-gallery diagnostics. Word selection and group construction use labels."""

from audit import np, P, read, save, json, inputs

out = []
pairs = []
info = []
for k in [0, 1]:
    unit = np.load(f"derived{k}.npz")
    y = unit["y"]
    N = len(y)
    C = len(np.unique(y))
    hard = unit["oracle25"] < 50
    c = read(f"../P301/{k}.npz")
    t = read(f"../P302/{k}.npz")
    ids = c["h"]
    ap = t["ap"].astype(float) * 100
    assert (
        np.array_equal(c["y"], y)
        and np.array_equal(t["y"], y)
        and ap.shape == (2, 32875, C)
    )
    dd, first, _, best, random_, _ = t["x"].astype(float).mean(0).T * 100
    W = ap[:, ids, :]
    ii = np.arange(N)
    chosen = W[:, ii, :, y]
    assert chosen.shape == (N, 2, 32)
    support = np.minimum(*W).max(1) >= 50
    found = support[ii, y]
    rival = support.sum(-1) - found
    assert (rival >= 0).all()
    rescue = np.zeros((N, C))
    check = []
    for h in (0, 1):
        idx = W[h].argmax(1)
        test = np.take_along_axis(W[1 - h], idx[:, None, :], axis=1)[:, 0, :]
        check.append(abs(test[ii, y] - t["x"][h, :, 3] * 100).max())
        rescue += test / 2
    assert np.max(check) < 0.0001
    other = np.array([rescue[y != label, label].mean() for label in range(C)])[y]
    other_hard = np.array(
        [rescue[hard & (y != label), label].mean() for label in range(C)]
    )[y]
    both = chosen.min(1)
    absent = (ids != c["w"][y, None]).all(1)
    own_count = (both >= 50).sum(1)
    assert np.array_equal(own_count > 0, found)
    print("recheck", k, check)
    own = both >= 50
    labels = own.any(1)
    no_exact = (own & (ids != c["w"][y, None])).any(1)
    rivals = rescue.copy()
    rivals[ii, y] = -1
    strongest = rivals.max(1)
    locked = []
    for h in [0, 1]:
        # Nominate class and token on one half only. Evaluate on the other.
        a = W[h].max(1)
        a[ii, y] = -1
        rival_class = a.argmax(1)
        token = W[h].argmax(1)[ii, rival_class]
        locked.append(W[1 - h, ii, token, rival_class])
    locked = np.mean(locked, axis=0)
    assert np.max(abs(rescue[ii, y] - best)) < 0.0001
    beats = (rescue + 1e-4 < best[:, None]).sum(1) / (C - 1)
    alt = np.logical_and(labels, rival > 0)
    draw = np.random.default_rng(42).integers(C, size=(10000, C))
    for key, mask in [
        ("all", np.ones(N, bool)),
        ("hard", hard),
        ("hard_no_exact", hard & absent),
        ("hard_has_support", hard & labels),
        ("easy", ~hard),
        ("Zbelow50", unit["z"] < 50),
        ("Zabove50", unit["z"] >= 50),
    ]:
        cnt = np.bincount(y[mask], minlength=C)
        den = cnt[draw].sum(1)
        ok = den > 0
        for tag, x in [
            ("dd_half", dd),
            ("first", first),
            ("label_pick", best),
            ("shuffled", random_),
            ("diffclass_hard", other_hard),
            ("label_minus_DD", best - dd),
            ("label_minus_shuffled", best - random_),
            ("label_minus_diffclass_hard", best - other_hard),
            ("match", 100.0 * labels),
            ("nonliteral", 100.0 * no_exact),
            ("rival", 100.0 * (rival > 0)),
            ("match_and_rival", 100.0 * alt),
            ("only_right", 100.0 * (labels & (rival == 0))),
            ("count_right", own_count),
            ("count_others", rival),
            ("support_first", 100.0 * own[:, 0]),
            ("true_beats_best_other", 100.0 * (best > strongest + 1e-4)),
            ("max_other", strongest),
            ("locked_other", locked),
            ("true_minus_locked", best - locked),
            ("beats_locked", 100.0 * (best > locked + 1e-4)),
            ("beats_fraction", 100.0 * beats),
            ("none_right", 100.0 * (~labels)),
            ("nonliteral_only", 100.0 * (no_exact & absent)),
        ]:
            val = np.bincount(y[mask], x[mask], minlength=C)
            ci = np.percentile(val[draw].sum(1)[ok] / den[ok], [2.5, 97.5])
            out.append(
                [
                    k + 1,
                    key,
                    tag,
                    int(mask.sum()),
                    sum(cnt > 0),
                    x[mask].mean(),
                    *ci,
                    sum(val > 0),
                ]
            )
    info.append([k + 1, list(map(float, check))])
save("transfer", "ext group metric n classes mean lo hi positive_classes", out)
P("transfer_check.json").write_text(
    json.dumps(dict(inputs=inputs, errors=info), indent=2) + "\n"
)

"""Compare on common IDs. Keep native topk and metrics even for exact KD ties."""
ATOL = 1e-6


def inversion(np, a, b, tol):
    # Within equal b, sorting a ascending prevents spurious inversions.
    def gaps(x, y):
        v = x[np.lexsort((x, y))].astype(np.float64)
        return np.maximum.accumulate(v) - v
    left, right = gaps(a, b), gaps(b, a)
    return dict(affected=int((left > 0).sum()), max_gap=float(max(left.max(), right.max())),
                outside=bool((left > tol).any() or (right > tol).any()))


def compare(e, x, ref, ix, label, gallery, modes, fixed):
    np = e.np
    ids = np.sort(ix)
    left = ref[:, ids]
    aligned = x[:, ix.argsort()]
    base = e.evaluate(left, label, gallery[ids])
    kd = lambda a: ((a + 1.) * .5).clamp(e.torch.finfo(a.dtype).eps, 1.).numpy()
    report = {}
    for i, mode in enumerate(modes):
        a, b = left[i], aligned[i]
        raw = inversion(np, a.numpy(), b.numpy(), 2 * ATOL)
        mapped = inversion(np, kd(a), kd(b), ATOL + 2 * np.finfo('f').eps)
        err = float((a.double() - b.double()).abs().max())
        report[mode] = dict(max_abs=err, raw=raw, kd=mapped,
            passed=err <= ATOL and not raw['outside'] and not mapped['outside'])
    for tag, y, order in [('aligned', aligned, ids), ('native', x, ix)]:
        delta = e.evaluate(y, label, gallery[order]) - base
        for i, mode in enumerate(modes):
            diff = {}
            for k in (100, 200, len(ids)):
                old = ids[e.ranked(left[i], k).numpy()]
                new = order[e.ranked(y[i], k).numpy()]
                diff[str(k)] = dict(positions=int((old != new).sum()),
                                    entered=np.setdiff1d(new, old).tolist(),
                                    left=np.setdiff1d(old, new).tolist())
            exact = not any(v['positions'] for v in diff.values()) and not delta[i].any()
            row = report[mode]
            row[tag] = dict(topk=diff, metrics_delta=delta[i].tolist(), exact=exact)
            if fixed and not exact:
                row['passed'] = False
    return report

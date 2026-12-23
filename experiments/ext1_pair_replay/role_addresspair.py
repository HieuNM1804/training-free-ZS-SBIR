"""Source matching after head permutations. Labels used only for post-encoding probes."""
from .radial import io, torch as t, np, freeze, normalize, radial, signed_root
from . import role_reindex as re, radial as rd


def fixed(seed):
    rng = np.random.default_rng(seed)
    x, y = np.abs(np.indices((7, 7)) - 3)
    group = (4 * np.minimum(x, y) + np.maximum(x, y)).ravel()
    ix = np.tile(np.arange(49), (12, 1))
    for head in ix:
        for g in np.unique(group):
            pos = np.flatnonzero(group == g)
            head[pos] = rng.permutation(pos)
    assert (group[ix] == group).all() and (np.sort(ix, axis=1) == np.arange(49)).all()
    return t.as_tensor(ix, device='cuda', dtype=t.long)


def stream(data, ij, sc, mode, stats):
    if isinstance(mode, str):
        yield from re.stream(data, ij, sc, mode, stats)
        return
    V, O, op, _ = data
    op = {k: x.double() for k, x in op.items()}
    ix = fixed(mode)
    err = []
    for l in range(0, len(V), 64):
        sl = slice(l, l + 64)
        a = O['attention'][sl].cuda().double()
        x = V[sl].cuda().double() * a.unsqueeze(-1)
        y = x.gather(2, ix[None, ..., None].expand_as(x))
        err.append((x.sum(2) - y.sum(2)).abs().amax())
        m = freeze.linear(y.transpose(1, 2).flatten(2), op)
        yield l, normalize(signed_root(radial(m)[:, ij[0], ij[1]]) * sc).float()
    i, j = t.triu_indices(12, 12, 1, device='cuda')
    stats.append([t.stack(err).max().item(), (ix[i] == ix[j]).double().mean().item()])


def check_class(S, k):
    S = S.double()
    n = k.bincount()
    assert len(n) == S.size(1) == 100 and n.min() > 0
    weight = 1 / n[k].double()
    pairs = (k[:, None] != k[None, :]) * weight[:, None] * weight[None, :] / 9900
    M = S[:, k]
    u = M.diag()[:, None] - M
    # Estimated attractiveness of each photo using only the other 98 sources.
    A = S.new_zeros(100, 100).index_add_(0, k, weight[:, None] * S)
    B = A.sum(0)[k]
    D = A.diag()[k, None] - A[k[:, None], k[None, :]]
    correction = (B[:, None] - B[None, :] - D + D.T) / 98
    i, j = 0, int((k != k[0]).nonzero()[0, 0])
    use = t.arange(100, device=S.device)
    use = (use != k[i]) & (use != k[j])
    direct = (A[use][:, k[i]] - A[use][:, k[j]]).mean()
    assert abs(correction[i, j] - direct) < 1e-10
    assert (correction + correction.T).abs().max() < 1e-10
    win = lambda m: .5 + .5 * m.sign()
    U = win(u)
    common = U * (1 - U.T) + U.T * (1 - U)
    wrong = (1 - U) * (1 - U.T)
    out = [(v * pairs).sum() for v in (U, common, wrong, win(u + u.T), win(u - correction))]
    assert abs(out[0] + out[1] / 2 + out[2] - 1) < 1e-10
    R = S - S.mean(1, keepdim=True)
    R = R - (R * weight[:, None]).sum(0) / 100
    rms = ((R.square() * weight[:, None]).sum() / 10000).sqrt()
    advantage = (R.gather(1, k[:, None]).flatten() * weight).sum() / 100
    return t.stack(out + [advantage / rms])


@t.inference_mode()
def run():
    io.setup()
    t.set_num_threads(2)
    q, g = [freeze.cached(k) for k in ['sketch', 'photo']]
    _, lab, src = io.labels()
    lab, src = lab.long(), src.long()
    y = lab[src]
    ids = src.unique()
    ids = ids[lab[ids].argsort(stable=True)]
    assert len(ids) == 2500 and lab[ids].bincount().eq(100).all()
    assert len(y) == 14179 and len(lab) == 17100
    pos = t.full_like(lab, -1)
    pos[ids] = t.arange(2500)
    k = pos[src] % 100
    assert t.equal(ids[y * 100 + k], src)
    col = (y[:, None] * 100 + t.arange(100)).cuda()
    ij = t.triu_indices(512, 512, device='cuda')
    sc = (1 + (ij[0] != ij[1]).double()).sqrt()
    Q0 = t.empty(len(y), len(sc), device='cuda', dtype=t.float32)
    G0 = t.empty(2500, len(sc), device='cuda', dtype=t.float32)
    G1 = t.empty_like(G0)
    stats, results, shifts = [], [], []
    for mode in ['native', 'rank', 'shell', 42, 43]:
        orig = mode == 'native'
        G = G0 if orig else G1
        G.fill_(t.nan)
        for l, z in stream(g, ij, sc, mode, stats):
            idx = pos[l:l + len(z)]
            keep = (idx >= 0).nonzero().flatten()
            G[idx[keep].cuda()] = z[keep.cuda()]
        assert l + len(z) == len(lab) and G.isnan().any().item() is False
        scores = t.empty(1 if orig else 3, len(y), 100, device='cuda')
        shift = []
        for l, z in stream(q, ij, sc, mode, stats):
            sl = slice(l, l + len(z))
            if orig:
                Q0[sl] = z
            shift.append((1 - (Q0[sl] * z).sum(1)).cpu().double())
            pairs = [(Q0[sl], G)]
            if not orig:
                pairs.extend([(z, G), (z, G0)])
            for j, (Q, P) in enumerate(pairs):
                scores[j, sl] = (Q @ P.T).gather(1, col[sl])
        assert l + len(z) == len(y)
        dq = (t.cat(shift) / src.bincount()[src]).sum().item() / 2500
        dg = t.cat([1 - (a * b).sum(1) for a, b in zip(G0.split(64), G.split(64))]).double().mean().item()
        shifts.append([dq, dg])
        for S in scores.cpu():
            row = t.stack([check_class(S[y == c], k[y == c]) for c in range(25)])
            results.append(row.numpy())
            print(mode, dq, dg, row.mean(0).numpy(), flush=True)
    assert max(a[0] for a in stats) < 1e-10
    np.savez_compressed(io.OUT/'role_addresspair.npz', a=results, stats=stats, shifts=shifts,
                        sk=q[-1]['sha256'], ph=g[-1]['sha256'], ck=io.visual.CHECKPOINT_SHA,
                        code=io.sha(__file__), body=io.sha(re.__file__), rad=io.sha(rd.__file__),
                        gpu=t.cuda.get_device_name(), modes=['native', 'rank', 'shell', '42', '43'])


if __name__ == '__main__':
    run()

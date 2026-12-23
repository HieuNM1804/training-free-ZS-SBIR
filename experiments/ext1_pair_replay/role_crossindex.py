"""Cross the two fixed, content-independent head assignments. Diagnostic only."""
from pathlib import Path
from .radial import io, torch as t, np, freeze, metric
from . import role_reindex as re, radial as rd, role_addresspair as pair


@t.inference_mode()
def run(sk=42, path=__file__):
    assert sk in (42, 43)
    ph = 85 - sk
    io.setup()
    t.set_num_threads(2)
    q, g = [freeze.cached(k) for k in ['sketch', 'photo']]
    _, lab, src = io.labels()
    y = lab[src]
    assert len(y) == 14179 and len(lab) == 17100
    ij = t.triu_indices(512, 512, device='cuda')
    sc = (1 + (ij[0] != ij[1]).double()).sqrt()
    bank = t.empty(len(lab), len(sc), device='cuda')
    stats = []
    for l, z in pair.stream(g, ij, sc, ph, stats):
        bank[l:l+len(z)] = z
    assert l + len(z) == len(lab)
    print('gallery done', ph, flush=True)
    rows = ((i, (u @ bank.T).cpu()) for i, u in pair.stream(q, ij, sc, sk, stats))
    sums, err = re.assess(rows, src, lab, y)
    print(sk, ph, sums.sum(0)/np.array([14179, 14179, 2500, 14179, 14179]), flush=True)
    assert max(a[0] for a in stats) < 1e-10
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'), sums=sums, stats=stats, err=err,
                        n=y.bincount().numpy(), sk=q[-1]['sha256'], ph=g[-1]['sha256'],
                        ck=io.visual.CHECKPOINT_SHA, seeds=[sk, ph], gpu=t.cuda.get_device_name(),
                        ev=io.sha(metric.evaluate.__file__), code=io.sha(path), body=io.sha(__file__),
                        pair=io.sha(pair.__file__), re=io.sha(re.__file__), rad=io.sha(rd.__file__))


if __name__ == '__main__':
    run()

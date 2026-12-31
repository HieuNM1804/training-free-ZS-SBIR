"""Label-based diagnostics on stored AP. No test-time patch selector is fitted."""
from pathlib import Path
import csv, hashlib, json
import numpy as np

here = Path(__file__).resolve().parent
path = here.parent / 'records' / 'apfive31_ap.npz'
audit = json.loads((here.parent / 'apfive31.audit.json').read_text(encoding='utf-8-sig'))
assert hashlib.sha256(path.read_bytes()).hexdigest() == audit['sha256']
rows = []
with np.load(path, allow_pickle=False) as data:
    for j, n in [('1', 14179), ('2', 12694)]:
        assert data[j+'names'][:6].tolist() == ['FP'] + ['top'+str(i) for i in range(1,6)]
        a = data[j+'ap'][:, :6].astype(float)
        assert a.shape == (n,6) and np.isfinite(a).all()
        fp = a[:,0]
        for k in (1, 5):
            d = a[:,1:k+1] - fp[:,None]
            win = d > 0
            can = win.any(1)
            least = np.where(can, np.where(win,d,np.inf).min(1), 0.)
            first = np.where(can, d[np.arange(n),win.argmax(1)], 0.)
            best = np.maximum(d.max(1), 0.)
            assert ((least <= first) & (first <= best)).all()
            assert np.allclose(least, [min((v for v in row if v>0),default=0.) for row in d])
            assert np.array_equal(fp+best, a[:,:k+1].max(1))
            desc = dict(split=j, n=n, k_attention=k, fp=fp.mean(), queries_with_win=can.sum(),
                        pct_both_win_and_drop10=100*(can & (d.min(axis=1)<=-10)).mean(),
                        pct_queries_with_win=100*can.mean(), pct_winning_candidates=100*win.mean(),
                        avg_gain_if_win=d[win].mean(), avg_loss_if_loss=d[d<0].mean(),
                        oracle_smallest_win_or_fp=(fp+least).mean(), oracle_first_win_or_fp=(fp+first).mean(),
                        oracle_best_or_fp=(fp+best).mean(), uniform_without_fp=a[:,1:k+1].mean())
            rows.append(desc)
with (here/'patch_vs_fp_oracle.csv').open('w',newline='',encoding='utf-8') as out:
    writer=csv.DictWriter(out,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

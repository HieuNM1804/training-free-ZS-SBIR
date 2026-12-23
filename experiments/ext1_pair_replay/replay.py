"""Additional diagnostic on the original frozen zero-data Ext-1 trajectory. No new descriptor."""
import json
import numpy as np
import torch
from experiments.ext1_visual_error_audit import trajectory as tr, audit

# A/B/C, fourth group, singleton. Rows are queries, not iid pairs.
@torch.inference_mode()
def run():
    tr.io.setup()
    q, mq = tr.read('sketch', 'patch')
    g, mg = tr.read('photo', 'patch')
    assert mq['stages'][20:23] == mg['stages'][20:23] == ['mlp10','attention11','mlp11']
    names, gl, src = tr.io.labels()
    sources, index = src.unique(return_inverse=True)
    y, gl = gl[src].numpy(), gl.numpy()
    peers = [np.flatnonzero(index.numpy()==s) for s in range(len(sources))]
    by_class = [np.where(gl[sources.numpy()]==c)[0] for c in range(len(names))]
    assert all(len(r)==100 for r in by_class)
    def ranks(a,b):
        # Use identical CPU topk and cosine batching to the archived audit, including ties.
        b = b.cuda()
        return np.concatenate([audit.order(x.cuda()@b.T).numpy() for x in a.split(64)])
    r = ranks(q[22],g[22])
    photo = ranks(g[22,sources],g[22])
    early_q = ranks(q[20],g[22])
    early_g = ranks(q[22],g[20])
    early_both = ranks(q[20],g[20])
    print('rank tables ready',flush=True)
    out = dict(sketch=mq['sha256'],photo=mg['sha256'],split='sketchy_1',seen=0,n=1024,
               fields=['loss','other_sketch_ok','other_photo_ok','early_q_ok','early_g_ok',
                       'early_both_ok','only_early_q','only_early_g','neither_single','source_hit'])
    for seed in (42, 43):
        rng = np.random.default_rng(seed)
        table = np.zeros((25,5,len(out['fields'])))
        for i,c in enumerate(y):
            s = index[i].item()
            pos, neg = np.flatnonzero(gl==c), np.flatnonzero(gl!=c)
            neg = neg[np.argsort(r[i,neg])]
            rp = r[i,pos].astype(float)
            before = np.searchsorted(r[i,neg],rp)
            w = before/(len(pos)*rp)
            if w.sum()==0:
                continue
            k = out['n']
            j = rng.choice(len(pos),size=k,p=w/w.sum())
            a,b = pos[j],neg[rng.integers(before[j])]
            assert np.all(r[i,b]<r[i,a])
            pool = peers[s][peers[s]!=i]
            other = rng.choice(by_class[c][by_class[c]!=s])
            def ok(z):
                return z[a]<z[b]
            own = ok(photo[s])
            if len(pool):
                redraw = ok(r[rng.choice(pool)])
                group = np.where(own,np.where(redraw,0,1),np.where(redraw,3,2))
            else:
                group = np.full(k,4)
            u,v = ok(early_q[i]),ok(early_g[i])
            vals = [np.ones(k),ok(r[rng.choice(peers[other])]),ok(photo[other]),u,v,
                    ok(early_both[i]),u&~v,v&~u,~u&~v,a==src[i].item()]
            table[c] += np.array([np.bincount(group,weights=f,minlength=5) for f in vals]).T*w.sum()/k
        out[str(seed)] = table.tolist()
        print(seed,table.sum(0).round(1),flush=True)
    out['code'] = tr.io.sha(__file__)
    (tr.io.OUT/'replay-ext1.json').write_text(json.dumps(out))

if __name__=='__main__':
    run()

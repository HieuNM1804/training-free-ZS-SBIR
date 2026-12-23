"""Reverse the conditioning to weigh newly introduced errors by the new AP denominators."""
import json
import numpy as np
import torch
from experiments.ext1_visual_error_audit import trajectory as tr, audit

@torch.inference_mode()
def run():
    tr.io.setup()
    q, mq = tr.read('sketch', 'patch')
    g, mg = tr.read('photo', 'patch')
    assert mq['stages'][20:23] == mg['stages'][20:23] == ['mlp10','attention11','mlp11']
    names, gl, src = tr.io.labels()
    y, gl = gl[src].numpy(), gl.numpy()
    def rank(a,b):
        b = b.cuda()
        return np.concatenate([audit.order(x.cuda()@b.T).numpy() for x in a.split(64)])
    r = rank(q[22],g[22])
    out = dict(sketch=mq['sha256'],photo=mg['sha256'],code=tr.io.sha(__file__),seen=0,split='sketchy_1')
    # First draw faults of the old ranking, then faults of each counterfactual ranking.
    def losses(a,b,seed):
        rng = np.random.default_rng(seed)
        t = np.zeros((25,2))
        for i,c in enumerate(y):
            pos = np.flatnonzero(gl==c)
            neg = np.flatnonzero(gl!=c)
            neg = neg[np.argsort(a[i,neg])]
            rp = a[i,pos].astype(float)
            before = np.searchsorted(a[i,neg],rp)
            w = before/(len(pos)*rp)
            if w.sum()==0:
                continue
            j = rng.choice(len(pos),size=2048,p=w/w.sum())
            u,v = pos[j],neg[rng.integers(before[j])]
            t[c] += w.sum()*np.array([1.,(b[i,u]<b[i,v]).mean()])
        return t.tolist()
    for key,s,h in [('query',20,22),('gallery',22,20),('both',20,20)]:
        z = rank(q[s],g[h])
        out[key]=[losses(r,z,44),losses(z,r,45)]
        print(key, np.array(out[key]).sum(1)*100/len(y), flush=True)
    (tr.io.OUT/'replay-check.json').write_text(json.dumps(out))

if __name__=='__main__':
    run()

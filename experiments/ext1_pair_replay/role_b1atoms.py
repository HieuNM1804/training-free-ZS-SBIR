"""Rank all 601 fixed one-hot queries before using any benchmark labels."""
from pathlib import Path
from .role_b1inverse import io,t,metric,pv,nt,np,normalize
from . import role_b1inverse as inv, role_b1spectrum as sp


def single_name(s,lab):
    # Share the evaluator's CPU rankings across the 25 after-the-fact label checks.
    assert s.shape==(601,17100) and s.dtype==t.float32 and s.device.type=='cpu'
    assert -1 <= s.min() <= s.max() <= 1
    results = []
    worst = 0.
    for batch in s.split(32):
        ranked = ((batch+1)*.5).clamp(min=t.finfo(s.dtype).eps,max=1.)
        full,mid,short = [lab[ranked.topk(k,dim=1,sorted=True).indices] for k in (len(lab),200,100)]
        def ap(labels,c):
            h = labels.eq(c)
            pos = t.arange(1,h.shape[1]+1,dtype=t.float32)
            return (h.cumsum(1)/pos*h).sum(1)/h.sum(1).clamp_min(1)
        col = []
        for c in range(25):
            metrics = t.stack([ap(full,c),short.eq(c).float().mean(1),ap(mid,c),mid.eq(c).float().mean(1)],1)
            y = t.tensor(c)
            pair = [(batch[-1],y)]
            ref = t.cat([metric.metrics.evaluate_batch(pair,lab,m,k)[0] for m,k in [(0,100),(200,200)]])
            worst = max(worst,float((ref-metrics[-1]).abs().max()))
            col.append(metrics)
        results.append(t.stack(col))
    assert worst<1.e-6
    return t.cat(results,1),worst


@t.inference_mode()
def run():
    io.setup()
    t.set_num_threads(2)
    ref,c = nt.cached()
    q,g = c['q'].cuda(),c['g'].cuda()
    Q,F = c['W'].cuda()
    m = pv.rebuild(*c['W'])
    A = m.output_atoms
    probs = sp.swap_order(inv.source(m,q).softmax(1),(100*(q@Q.T)).softmax(1).double())
    feats = sp.swap_order(g.double()@A.T,(100*(g@F.T)).softmax(1).double())
    scores = [normalize(A,dim=1).float()@g.T,feats[1].T.float(),
              (feats[2]/A.norm(dim=1)).T.float(),feats[3].T.float()]
    assert all(v.shape==(601,len(g)) for v in scores)
    # Attach each class to the same precomputed 601 rankings for evaluation only.
    _,lab,src = io.labels()
    target = lab[src]
    n = target.bincount()
    weights,hard = [],[]
    for prob in probs:
        prob = prob/prob.sum(1,keepdim=True)
        idx = prob.argmax(1)
        weights.append(t.stack([prob[target==k].sum(0) for k in range(25)]))
        hard.append(t.stack([idx[target==k].bincount(minlength=601) for k in range(25)]))
    masses = t.stack(weights)
    counts = t.stack(hard)
    t.testing.assert_close(masses.sum(-1),n.double().cuda().expand(4,-1),rtol=1.e-11,atol=1.e-11)
    atoms,errors = [],[]
    for j,v in enumerate(scores):
        a,e = single_name(v.contiguous().cpu(),lab)
        print(j,e,a.amax(1).mean(0).tolist(),flush=True)
        atoms.append(a.numpy())
        errors.append(e)
    np.savez_compressed(io.OUT/(Path(__file__).stem+'.npz'),atoms=atoms,errors=errors,
        masses=masses.cpu().numpy(),counts=counts.cpu().numpy(),g=lab.numpy(),src=src.numpy(),
        code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),nt=io.sha(nt.__file__),
        inv=io.sha(inv.__file__),sp=io.sha(sp.__file__),pv=io.sha(pv.__file__),cache=ref['cache'],
        ck=io.visual.CHECKPOINT_SHA,evaluator=io.sha(metric.evaluate.__file__),
        reference=io.sha(metric.metrics.__file__),gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()

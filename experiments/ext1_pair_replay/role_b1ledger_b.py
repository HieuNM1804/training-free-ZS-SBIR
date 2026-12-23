"""Same ranking, repeated with B1-fixed contexts to audit reference sensitivity."""
from pathlib import Path
from .role_b1risk import t,io,nt,pv,np,metric,paired,inv
from . import role_b1risk as risk,refine_measure as rm,role_b1ledger as original


@t.inference_mode()
def run(path=__file__,part=0):
    io.setup()
    t.set_num_threads(2)
    ref,c = nt.cached()
    q,g,W = c['q'].cuda(),c['g'].cuda(),c['W'].cuda()
    T,mu = rm.bank(c)
    m = pv.rebuild(*c['W'])
    L = inv.source(m,q)
    R = g.double()@m.output_atoms.T
    def features(k,x,role):
        if k=='W0':
            return (100*(x@W[role].T)).softmax(1)
        if k=='U':
            return (100*(x@T[role].T)).softmax(1)
        h = rm.embed(x,T[role],mu,False)
        return h/h.sum(1,keepdim=True) if k=='h' else h
    tags = [('W0','z'),('h','U')][part]
    _,y,s = io.labels()
    fold = risk.split(y,s).cuda()
    old = io.OUT/'role_b1risk.npz'
    np.testing.assert_array_equal(fold.cpu().numpy(),np.load(old)['fold'])
    witness = []
    for f in range(4):
        use = fold==f
        word = paired.name_ap(R[use],y.cuda()[use],R.new_ones(625)).argmax(1)
        witness.append((L[:,word],R[:,word]))
    rows = []
    for k in tags:
        print('start',k,flush=True)
        X = features(k,q,0)
        Y = features(k,g,1)
        rows.append(original.account(X,Y,y,s,witness,fold))
        del X,Y
    totals,ap,errors = zip(*rows)
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),part=part,tags=tags,
        totals=np.stack(totals),ap=np.stack(ap),errors=errors,src=s.numpy(),g=y.numpy(),
        old=io.sha(old),risk=io.sha(risk.__file__),pv=io.sha(pv.__file__),nt=io.sha(nt.__file__),
        paired=io.sha(paired.__file__),rm=io.sha(rm.__file__),code=io.sha(path),body=io.sha(__file__),
        original=io.sha(original.__file__),inv=io.sha(inv.__file__),
        cache=ref['cache'],ck=io.visual.CHECKPOINT_SHA,ref=io.sha(io.OUT/'native_support.npz'),
        gpu=t.cuda.get_device_name(),evaluator=io.sha(metric.evaluate.__file__))


if __name__=='__main__':
    run()

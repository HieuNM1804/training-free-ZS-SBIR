"""Keep the W0 label-assisted flags fixed while reassigning exact official AP losses."""
from pathlib import Path
from .role_b1risk import t,io,nt,pv,np,metric,paired
from . import role_b1risk as risk,refine_measure as rm


def account(X,Y,y,s,witness,fold):
    orders,ap,err = risk.ordering(X,Y,y,s)
    y,s = y.cuda(),s.cuda()
    totals = t.zeros(25,25,2,2,2,device=X.device,dtype=t.double)
    cost = t.zeros(len(X),device=X.device,dtype=t.double)
    for c in range(25):
        for qf in range(4):
            sel = t.where((y[s]==c)&(fold[s]==qf))[0]
            for ids in sel.split(32):
                order = orders[ids.cpu()].cuda().long()
                prepared = risk.prepare(order,c,y)
                for f,(Q,R) in enumerate(witness):
                    if qf==f:
                        continue
                    a = risk.assign(prepared,c,y,fold,qf,f,R)
                    win = Q[ids,c][:,None]>Q[ids]
                    cost[ids] += a.sum((1,2,3))
                    for q in (0,1):
                        totals[c,:,q] += (a*(win==q)[:,:,None,None]).sum(0)
    delta = float((cost.cpu()+ap.double()-1).abs().max())
    assert delta<1.e-6 and totals.min()>-1.e-7
    print('budget',float(ap.double().mean()),err,delta,flush=True)
    return totals.cpu().numpy(),ap.numpy(),[err,delta]


@t.inference_mode()
def run(path=__file__,part=0):
    io.setup()
    t.set_num_threads(2)
    ref,c = nt.cached()
    q,g,W = c['q'].cuda(),c['g'].cuda(),c['W'].cuda()
    T,mu = rm.bank(c)
    L = (100*(q@W[0].T)).double()
    R = (100*(g@W[1].T)).softmax(1).double()
    base = pv.query(pv.rebuild(*c['W']),q,601,30.)
    def features(k,x,role):
        if k=='B1':
            return base if role==0 else g
        if k=='U':
            return (100*(x@T[role].T)).softmax(1)
        h = rm.embed(x,T[role],mu,False)
        return h/h.sum(1,keepdim=True) if k=='h' else h
    tags = [('B1','z'),('h','U')][part]
    _,y,s = io.labels()
    fold = risk.split(y,s).cuda()
    old = io.OUT/'role_b1risk_w.npz'
    np.testing.assert_array_equal(fold.cpu().numpy(),np.load(old)['fold'])
    witness = []
    for f in range(4):
        use = fold==f
        word = paired.name_ap(R[use],y.cuda()[use],R.new_ones(625)).argmax(1)
        witness.append((L[:,word],R[:,word]))
    rows = []
    for k in tags:
        print('start',k,flush=True)
        # The encoder reads only the cached images, prompt constants and checkpoint.
        X = features(k,q,0)
        Y = features(k,g,1)
        rows.append(account(X,Y,y,s,witness,fold))
        del X,Y
    totals,ap,errors = zip(*rows)
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),part=part,tags=tags,
        totals=np.stack(totals),ap=np.stack(ap),errors=errors,src=s.numpy(),g=y.numpy(),
        old=io.sha(old),risk=io.sha(risk.__file__),pv=io.sha(pv.__file__),nt=io.sha(nt.__file__),
        paired=io.sha(paired.__file__),rm=io.sha(rm.__file__),code=io.sha(path),body=io.sha(__file__),
        cache=ref['cache'],ck=io.visual.CHECKPOINT_SHA,ref=io.sha(io.OUT/'native_support.npz'),
        gpu=t.cuda.get_device_name(),evaluator=io.sha(metric.evaluate.__file__))


if __name__=='__main__':
    run()

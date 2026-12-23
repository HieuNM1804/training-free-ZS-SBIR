"""Re-evaluate only the locked product reference from role_metricshift."""
from pathlib import Path
from .role_b1risk import t,io,nt,pv,np,metric,paired,inv
from . import role_b1risk as risk


def official(B,G,Q,R,lab,s):
    out,orders,err = [],[],0.
    for l in range(0,len(s),64):
        sl = slice(l,l+64)
        score = ((B[sl]@G.T)*(Q[sl]@R.T)).cpu()
        actual = metric.evaluate.batched_metrics(score,lab[s[sl]],lab,0,100)
        chk = metric.metrics.evaluate_batch([(score[-1],lab[s[sl][-1]])],lab,0,100)[0]
        err = max(err,float((actual[-1]-chk).abs().amax()))
        out.append(actual[:,0])
        v = ((score+1)*.5).clamp(min=t.finfo(score.dtype).eps,max=1.)
        orders.append(v.topk(len(lab),dim=1,sorted=True).indices.short())
    assert err<1.e-6
    return t.cat(orders),t.cat(out),err


@t.inference_mode()
def run(path=__file__,part=0):
    io.setup()
    t.set_num_threads(2)
    ref,c = nt.cached()
    q,g,W = c['q'].cuda(),c['g'].cuda(),c['W'].cuda()
    m = pv.rebuild(*c['W'])
    base = pv.query(m,q,601,30.)
    qlog = 100*(q@W[0].T)
    q0,g0 = qlog.softmax(1),(100*(g@W[1].T)).softmax(1)
    L,R = (inv.source(m,q),g.double()@m.output_atoms.T) if part==0 else (qlog.double(),g0.double())
    _,y,s = io.labels()
    orders,ap,err = official(base,g,q0,g0,y,s)
    print('reference',float(ap.double().mean()),err,flush=True)
    fold = risk.split(y,s).cuda()
    old = io.OUT/('role_b1risk'+('_w' if part else '')+'.npz')
    np.testing.assert_array_equal(fold.cpu().numpy(),np.load(old)['fold'])
    y,s = y.cuda(),s.cuda()
    witness = []
    for f in range(4):
        use = fold==f
        word = paired.name_ap(R[use],y[use],R.new_ones(625)).argmax(1)
        witness.append((L[:,word],R[:,word]))
    totals = t.zeros(25,25,2,2,2,device=q.device,dtype=t.double)
    cost = t.zeros(len(q),device=q.device,dtype=t.double)
    for k in range(25):
        for h in range(4):
            sel = t.where((y[s]==k)&(fold[s]==h))[0]
            for ids in sel.split(32):
                prepared = risk.prepare(orders[ids.cpu()].cuda().long(),k,y)
                for f,(A,D) in enumerate(witness):
                    if h==f:
                        continue
                    fees = risk.assign(prepared,k,y,fold,h,f,D)
                    win = A[ids,k][:,None]>A[ids]
                    cost[ids] += fees.sum((1,2,3))
                    for flag in (0,1):
                        totals[k,:,flag] += (fees*(win==flag)[:,:,None,None]).sum(0)
    delta = float((cost.cpu()+ap.double()-1).abs().max())
    assert delta<1.e-6 and totals.min()>-1.e-7
    print('budget',delta,flush=True)
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),part=part,totals=totals.cpu().numpy(),
        ap=ap.numpy(),errors=[err,delta],src=s.cpu().numpy(),g=y.cpu().numpy(),
        old=io.sha(old),risk=io.sha(risk.__file__),pv=io.sha(pv.__file__),nt=io.sha(nt.__file__),
        paired=io.sha(paired.__file__),inv=io.sha(inv.__file__),code=io.sha(path),body=io.sha(__file__),
        cache=ref['cache'],ck=io.visual.CHECKPOINT_SHA,ref=io.sha(io.OUT/'native_support.npz'),
        gpu=t.cuda.get_device_name(),evaluator=io.sha(metric.evaluate.__file__))


if __name__=='__main__':
    run()

"""Ext-1 post-ranking diagnosis. No query- or gallery-dependent retrieval method."""
from pathlib import Path
from .radial import torch as t,np,io,metric
from . import native_ties as nt,refine_measure as rm


def order(a):
    u = ((a+1)*.5).clamp(min=t.finfo(a.dtype).eps,max=1.)
    return u.topk(u.shape[1],1,sorted=True).indices


def metrics(a,labels,y,errs):
    rows = []
    for m,k in [(0,100),(200,200)]:
        batch = metric.evaluate.batched_metrics(a,labels,y,m,k)
        ref = metric.metrics.evaluate_batch([(a[-1],labels[-1])],y,m,k)
        errs.append(float((batch[-1]-ref[0]).abs().max()))
        rows.append(batch)
    return t.cat(rows,1)


def stats(z,L,i,scale):
    p = z/scale
    column = i[:,None]
    def val(v):
        return v.gather(1,column)
    rank = [1+(v>val(v)).sum(1,keepdim=True) for v in (L,p,z)]
    return t.cat([val(L),val(p),val(z)]+rank,1)


@t.inference_mode()
def run():
    io.setup()
    t.set_num_threads(2)
    ref,c = nt.cached()
    T,mu = rm.bank(c)
    q,g = c['q'].cuda(),c['g'].cuda()
    Q,G = rm.embed(q,T[0],mu,False),rm.embed(g,T[1],mu,False)
    scale = (mu.min()/mu).sqrt()
    raw = []
    for v in G.split(256):
        raw.append((v.double()/scale).sum(1))
    total = t.cat(raw)
    assert (total-1).abs().max()<1.e-5
    y,src = [t.from_numpy(ref[k]).long() for k in ('g','s')]
    logs,errors = {},[]
    def push(key,x):
        logs.setdefault(key,[]).append(x.cpu())
    for l in range(0,len(Q),64):
        sl = slice(l,l+64)
        X = Q[sl]
        a = (X@G.T).cpu()
        idx = order(a)
        # All labels are for retrospective examination only.
        labels = y[src[sl]]
        hit = y[idx]==labels[:,None]
        first = idx[:,0]
        rivalpos = (hit!=hit[:,:1]).int().argmax(1)
        rival = idx.gather(1,rivalpos[:,None]).flatten()
        push('first',first)
        push('rival',rival)
        push('baseline',metrics(a,labels,y,errors))
        rawq = 100*(q[sl]@T[0].T)
        nums,info,qs,gs,ranks,cf = [],[],[],[],[],[]
        for target,which in [(first,0),(first,1),(rival,0)]:
            at = target.cuda()
            Y = G[at]
            products = X*Y
            i = products.topk(2,1).indices[:,which]
            val = products.gather(1,i[:,None])
            full = products.double().sum(1,keepdim=True)
            assert full.min()>0
            t.testing.assert_close(full,a.gather(1,target[:,None]).cuda().double(),atol=1.e-9,rtol=1.e-4)
            rest = (X.scatter(1,i[:,None],0.)@G.T)
            keep = total[None,:]-G.T[i].double()/scale[i,None]
            assert keep.min()>0 and rest.min()>=0
            # G is relative to the fixed prior on surviving terms. A constant
            # query factor never enters this diagnostic.
            ren = (rest.double()/keep).float()
            assert ren.max()<1.00001
            nums.append(i)
            info.append(t.cat([full,val/full,rest.gather(1,at[:,None]),ren.gather(1,at[:,None])],1).float())
            qs.append(stats(X,rawq,i,scale))
            gs.append(stats(Y,100*(g[at]@T[1].T),i,scale))
            rank = [1+(idx==target[:,None]).int().argmax(1)]
            tmp = []
            for adj in [rest.cpu(),ren.cpu()]:
                rank.append(1+(order(adj)==target[:,None]).int().argmax(1))
                if target is first:
                    tmp.append(metrics(adj,labels,y,errors))
            if tmp:
                cf.extend(tmp)
            ranks.append(t.stack(rank,1))
        for key,v in [('word',nums),('terms',info),('query',qs),('gallery',gs),('ranks',ranks),('cf',cf)]:
            push(key,t.stack(v,1))
        if l%4096==0:
            print(l,max(errors),flush=True)
    assert max(errors)<1.e-6
    out = {k:t.cat(v).numpy() for k,v in logs.items()}
    print(out['baseline'].astype(float).mean(0),out['cf'].astype(float).mean(0),flush=True)
    np.savez_compressed(io.OUT/(Path(__file__).stem+'.npz'),**out,
        g=y.numpy(),src=src.numpy(),err=max(errors),norm=float(abs(total-1).max()),seed=42,
        nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),ev=io.sha(metric.evaluate.__file__),
        ref=io.sha(io.OUT/'native_support.npz'),ck=io.visual.CHECKPOINT_SHA,cache=ref['cache'],
        code=io.sha(__file__),gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()

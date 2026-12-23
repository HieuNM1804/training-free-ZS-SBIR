"""Unbiased post-ranking samples from the exact 1-AP ledger, with fixed labels."""
from pathlib import Path
from .role_b1risk import t,np,io,metric,nt,pv,inv,paired
from . import role_b1risk as risk


def draw(order,lab,c,src,fold,uniform):
    B,G = order.shape
    hit = lab[order]==c
    rank = t.arange(1,G+1,device=order.device).expand_as(order)[hit].view(B,-1)
    P = rank.size(1)
    count = rank-t.arange(1,P+1,device=order.device)
    loss = count.double()/rank/P
    cdf = loss.cumsum(1)
    mass = cdf[:,-1]
    index = t.searchsorted(cdf,uniform[0]*mass[:,None],right=True).clamp_max(P-1)
    wrong = (uniform[1]*count.gather(1,index)).long()
    a = order[hit].view(B,-1).gather(1,index)
    b = order[~hit].view(B,-1).gather(1,wrong)
    h = t.arange(4,device=order.device)
    ok = (fold[src,None,None]!=h)&(fold[a][:,:,None]!=h)&(fold[b][:,:,None]!=h)
    pos = (uniform[2]*ok.sum(2)).long()
    f = (ok.long().cumsum(2)<=pos[:,:,None]).sum(2)
    assert (ok.gather(2,f[:,:,None])).all()
    return a,b,f,mass


def attribute(p,d,i,j):
    # d = r(positive) - r(negative); the exact positive query-only scale cancels.
    l = t.arange(len(p),device=d.device)
    k = (p[l,i]-p[l,j])*(d[l,i]-d[l,j])/2
    base = (p[l,i]+p[l,j])*(d[l,i]+d[l,j])/2
    all_terms = p*d
    margin = all_terms.sum(1)
    all_terms[l,i] = 0.
    all_terms[l,j] = 0.
    rest = all_terms.sum(1)
    single = all_terms.amin(1)+k+base<=0
    err = (k+base+rest-margin).abs().amax()
    assert err<1.e-9 and (k>=0).all()
    invert = margin<0
    C,M = base+k<=0,rest+k<=0
    both = invert&C&M
    together = invert&~C&~M
    won = invert&~C&M
    return t.stack([~invert,invert&C&~M,won,both,together,won&single,k<=0],1),err


@t.inference_mode()
def run(path=__file__,kind=0):
    io.setup()
    t.set_num_threads(2)
    ref,c = nt.cached()
    q,g = c['q'].cuda(),c['g'].cuda()
    D,F = c['W'].cuda()
    if kind==0:
        model = pv.rebuild(*c['W'])
        X,Y = pv.query(model,q,601,30.),g
        L = inv.source(model,q)
        prob = L.softmax(1)
        R = g.double()@model.output_atoms.T
    else:
        L = (100*(q@D.T)).double()
        X = L.float().softmax(1)
        Y = (100*(g@F.T)).softmax(1)
        R,prob = Y.double(),X.double()
    _,y,s = io.labels()
    orders,ap,err = risk.ordering(X,Y,y,s)
    oldpath = io.OUT/('role_b1risk'+('_w' if kind else '')+'.npz')
    old = np.load(oldpath)
    np.testing.assert_array_equal(ap.numpy(),old['ap'])
    fold = risk.split(y,s)
    np.testing.assert_array_equal(fold.numpy(),old['fold'])
    y,s,fold = [x.cuda() for x in (y,s,fold)]
    words = []
    for f in range(4):
        use = fold==f
        table = paired.name_ap(R[use],y[use],R.new_ones(625))
        words.append(table.argmax(1))
    words = t.stack(words)
    gen = t.Generator(device='cuda').manual_seed(42)
    N = 512
    counts = t.zeros(len(q),7,dtype=t.long,device='cuda')
    fees = t.zeros(len(q),device='cuda',dtype=t.double)
    check = t.tensor(0.,device='cuda',dtype=t.double)
    for label in range(25):
        for ids in t.where(y[s]==label)[0].split(32):
            order = orders[ids.cpu()].cuda().long()
            U = t.rand(3,len(ids),N,device='cuda',dtype=t.double,generator=gen)
            a,b,f,fees[ids] = draw(order,y,label,s[ids],fold,U)
            i,j = words[f,label],words[f,y[b]]
            ok = ((L[ids[:,None],i]>L[ids[:,None],j])&(R[a,i]>R[a,j])&
                  (R[b,i]<R[b,j])&(fees[ids,None]>0))
            row,col = ok.nonzero(as_tuple=True)
            for lo in range(0,len(row),4096):
                rr,cc = row[lo:lo+4096],col[lo:lo+4096]
                part = (rr,cc)
                v,e = attribute(prob[ids[rr]],R[a[part]]-R[b[part]],i[part],j[part])
                counts.index_add_(0,ids[rr],v.long())
                check = t.maximum(e,check)
        if label%5==4:
            print(label,float(check),flush=True)
    np.testing.assert_allclose(fees.cpu().numpy(),old['cost'],atol=1.e-9,rtol=0)
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),kind=kind,N=N,seed=42,counts=counts.cpu().short().numpy(),
        old=io.sha(oldpath),check=float(check),err=err,code=io.sha(path),body=io.sha(__file__),
        risk=io.sha(risk.__file__),source=io.sha(paired.__file__),pv=io.sha(pv.__file__),nt=io.sha(nt.__file__),
        inv=io.sha(inv.__file__),cache=ref['cache'],ck=io.visual.CHECKPOINT_SHA,ref=io.sha(io.OUT/'native_support.npz'),
        evaluator=io.sha(metric.evaluate.__file__),gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()

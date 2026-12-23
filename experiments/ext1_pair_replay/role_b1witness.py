"""Can a visible leading component identify a decisive third name? No ranking changes."""
from pathlib import Path
from . import role_b1duel as duel
from .role_b1duel import t,io,nt,pv,np,inv,risk,paired,draw,attribute,metric


def observed(p,A,B,i,j,positive_rate,negative_rate):
    l = t.arange(len(p),device=p.device)
    u,v = p*A,p*B
    x,y = u.argmax(1),v.argmax(1)
    terms = p*(A-B)
    other = (i!=y)&(j!=y)
    m = terms.sum(1)
    alone = other&(terms[l,i]+terms[l,j]+terms[l,y]<=0)
    need = other&(m-terms[l,y]>0)
    terms[l,i] = 0.
    terms[l,j] = 0.
    bound = m-terms.amin(1)>0
    decisive = alone&need
    match = x==y
    case = t.stack([other,alone,need,decisive,bound,match,p.argmax(1)==y,B.argmax(1)==y,
                    A[l,y]>0,decisive&~match,decisive&match],1)
    frequencies = t.stack([positive_rate,negative_rate,positive_rate*decisive,negative_rate*decisive],1)
    return t.cat([case.double(),frequencies],1)


def leading(p,R,classes):
    n = int(classes.max())+1
    lead = t.cat([(p[:,None,:]*v).argmax(2) for v in R.split(2048)],1)
    freq = t.zeros(len(p),n*R.size(1),device=p.device,dtype=t.long)
    freq.scatter_add_(1,lead+R.size(1)*classes,t.ones_like(lead))
    return lead,freq.view(len(p),n,-1).double()/classes.bincount()[None,:,None]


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
        X,Y = L.float().softmax(1),(100*(g@F.T)).softmax(1)
        R,prob = Y.double(),X.double()
    _,y,s = io.labels()
    orders,ap,err = risk.ordering(X,Y,y,s)
    suffix = '_w' if kind else ''
    ledger = io.OUT/('role_b1risk'+suffix+'.npz')
    oldpath = io.OUT/('role_b1duel'+suffix+'.npz')
    old,prev = np.load(ledger),np.load(oldpath)
    assert prev['old']==io.sha(ledger) and prev['body']==io.sha(duel.__file__)
    np.testing.assert_array_equal(ap.numpy(),old['ap'])
    fold = risk.split(y,s)
    np.testing.assert_array_equal(fold.numpy(),old['fold'])
    y,s,fold = [x.cuda() for x in (y,s,fold)]
    words = []
    for f in range(4):
        use = fold==f
        words.append(paired.name_ap(R[use],y[use],R.new_ones(625)).argmax(1))
    words = t.stack(words)
    gen = t.Generator(device='cuda').manual_seed(42)
    N = 512
    counts = t.zeros(len(q),7,dtype=t.long,device='cuda')
    fees = t.zeros(len(q),device='cuda',dtype=t.double)
    stats = t.zeros(len(q),15,device='cuda',dtype=t.double)
    for label in range(25):
        for ids in t.where(y[s]==label)[0].split(32):
            order = orders[ids.cpu()].cuda().long()
            U = t.rand(3,len(ids),N,device='cuda',dtype=t.double,generator=gen)
            a,b,f,fees[ids] = draw(order,y,label,s[ids],fold,U)
            i,j = words[f,label],words[f,y[b]]
            ok = ((L[ids[:,None],i]>L[ids[:,None],j])&(R[a,i]>R[a,j])&
                  (R[b,i]<R[b,j])&(fees[ids,None]>0))
            row,col = ok.nonzero(as_tuple=True)
            lead,rate = leading(prob[ids],R,y)
            for lo in range(0,len(row),4096):
                rr,cc = row[lo:lo+4096],col[lo:lo+4096]
                part = (rr,cc)
                v,_ = attribute(prob[ids[rr]],R[a[part]]-R[b[part]],i[part],j[part])
                counts.index_add_(0,ids[rr],v.long())
                rr,cc = rr[v[:,2]],cc[v[:,2]]
                if not len(rr):
                    continue
                part = (rr,cc)
                ia,ib = a[part],b[part]
                iw = lead[rr,ib]
                positive = rate[rr,label,iw]
                negative = rate[rr,y[ib],iw]
                val = observed(prob[ids[rr]],R[ia],R[ib],i[part],j[part],positive,negative)
                stats.index_add_(0,ids[rr],val)
        if label%5==4:
            print(label,stats.sum(0).tolist()[:6],flush=True)
    np.testing.assert_array_equal(counts.cpu().numpy(),prev['counts'])
    np.testing.assert_allclose(fees.cpu().numpy(),old['cost'],atol=1.e-9,rtol=0)
    z = stats*fees[:,None]/N
    sums = t.stack([z[y[s]==k].sum(0) for k in range(25)])
    np.savez_compressed(io.OUT/(Path(path).stem+'.npz'),kind=kind,sums=sums.cpu().numpy(),
        old=io.sha(oldpath),err=err,code=io.sha(path),body=io.sha(__file__),duel=io.sha(duel.__file__),
        risk=io.sha(risk.__file__),source=io.sha(paired.__file__),pv=io.sha(pv.__file__),nt=io.sha(nt.__file__),
        inv=io.sha(inv.__file__),cache=ref['cache'],ck=io.visual.CHECKPOINT_SHA,ref=io.sha(io.OUT/'native_support.npz'),
        evaluator=io.sha(metric.evaluate.__file__),gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()

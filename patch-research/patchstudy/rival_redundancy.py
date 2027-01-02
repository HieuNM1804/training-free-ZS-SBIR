"""Label-conditioned comparison of word maps. Does the specific sketch induce extra redundancy?"""
from tail_specificity import *
from write_covariance import desc
from direct_core import verified
import torch.nn.functional as F


def controls(files,qs,gl,y):
    to_id={(p.parent.name,p.stem):k for k,p in enumerate(files)}
    source=np.array([to_id[(p.parent.name,p.stem.rsplit('-',1)[0])] for p in qs])
    assert np.array_equal(gl[source],y)
    rng=np.random.default_rng(42)
    def donor(test):
        v=np.arange(len(y))
        again=np.ones(len(y),bool)
        while again.any():
            v[again]=rng.integers(0,len(y),again.sum())
            again=~test(v)
        return t.tensor(v,device='cuda')
    return donor(lambda v:(source[v]!=source)&(y[v]==y)),donor(lambda v:y[v]!=y)


def profile(idx,words,mask,X,T):
    def kernel(v):
        u=F.normalize(v,dim=2)
        dot=(u@u.mT).square()
        return dot
    n=mask.sum(1)
    assert n.min()>=2
    keep=mask[:,None]&mask[:,:,None]&~t.eye(32,dtype=t.bool,device=T.device)
    r=[]
    for sel,w,valid,count in zip(idx.split(512),words.split(512),keep.split(512),n.split(512)):
        Y=T[w]
        maps=Y@X[sel].double().mT
        avg=lambda z:(kernel(z)*valid).sum((1,2))/(count*(count-1))
        r.append(t.stack([avg(maps),avg(Y)],1))
    return t.cat(r)


def compare(vote_a,vote_b,Y,w,ok,X,T,same,diff):
    (a,_),_,_=vote_a
    (b,_),_,_=vote_b
    ix=t.arange(len(Y),device=Y.device)
    m=a.clone()
    m[ix,Y]=-1.
    rival=m.argmax(1)
    wrong=(a[ix,rival]>a[ix,Y])&(b[ix,rival]>b[ix,Y])
    ids=w[:,32:].view(len(Y),15,32)
    keep=ok[Y[:,None,None],ids]
    bad=ok[rival[:,None,None],ids]
    # With P@200 >= 50 a tie on exactly 100 hits is possible. Exclude ambiguous terms.
    good=keep&~bad
    opp=bad&~keep
    rows,k=t.where(wrong[:,None]&(good.sum(2)>=2)&(opp.sum(2)>=2))
    assert len(rows)>0
    terms=ids[rows,k]
    out=[]
    for index in (ix,same,diff):
        def one(v):
            return profile(index[rows],terms,v[rows,k],X,T)
        out.append(t.cat([one(good),one(opp)],1))
    z=t.stack(out,1)
    assert t.equal(z[:,0,1::2],z[:,1,1::2]) and t.equal(z[:,0,1::2],z[:,2,1::2])
    data=t.zeros(len(Y),z.size(1),z.size(2),device=Y.device,dtype=z.dtype)
    for pos in range(15):
        sel=k==pos
        data[rows[sel]]+=z[sel]
    count=t.bincount(rows,minlength=len(Y))
    return data/count[:,None,None].clamp_min(1),count,wrong


def report(z,counts,wrong,Y,ap):
    alive=counts>0
    usable=alive.any(0)
    d=(z.sum(0)/alive.sum(0).clamp_min(1)[:,None,None])[usable].cpu().numpy()
    y=Y[usable].cpu().numpy()
    ci=lambda v:interval(v,y)
    r=d[:,:,2]-d[:,:,0]
    return dict(n=len(y),classes=len(set(y)),blocks=counts.sum(1).tolist(),stable=int(wrong.any(0).sum()),
         correct=ci(d[:,0,0]),rival=ci(d[:,0,2]),own_gap=ci(r[:,0]),same_gap=ci(r[:,1]),
         other_gap=ci(r[:,2]),text_gap=ci(d[:,0,3]-d[:,0,1]),vs_same=ci(r[:,0]-r[:,1]),
         vs_other=ci(r[:,0]-r[:,2]),max_if_perfect=interval(usable.cpu().numpy()*(100-ap),Y.cpu().numpy()))

def run(j,m):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    prior=earlier(j,sha,'write_covariance')
    split=earlier(j,sha,'stable_terms')
    T=T.double()
    s=score(f,Q,None,h,B,T)
    ck=shots(j,m,score,s,T)
    w=prefix(Q,T)
    p=post(B.double(),T)
    name='writes_q'+j+'.npy'
    meta=earlier(j,sha,'write_encode')['checked']['q']
    sha[name]=verified((name,'write_encode'))
    assert sha[name]==meta['sha'] and meta['source']==sha['ce_tokens'+j+'.npy']
    x=t.as_tensor(np.load(name,mmap_mode='c'),device='cuda')
    X=desc((f,x[:,0],x[:,1]))[1]
    del x
    names,L,Y,pi=labels(j)
    rows,ranks,metrics,maps,_,_=grade(j,s)
    s.clear()
    for k in metrics:assert np.max(abs(np.subtract(metrics[k],prior['metrics'][k])))<1.e-6
    _,files,gl,qs,_=paths('sketchy_'+j)
    folds,info=partition(j,files,gl.numpy(),pi)
    assert info==split['partition']
    c=int(j)-1
    tables=[]
    checks=[]
    for sub in folds:
        v=p[sub].T
        gt=gl.cuda()[sub]
        order=t.cat([x.argsort(dim=1,descending=True,stable=True).int() for x in v.split(512)])
        u=all_ap(order,gt,len(names),c)
        checks.append(check_words(order,u,gt,c))
        # P@200 on both splits, independently checked on all words against direct hit counting.
        prec=t.zeros(len(u),len(names),device=p.device,dtype=t.long)
        prec.scatter_add_(1,gt[order[:,:200].long()],t.ones_like(order[:,:200],dtype=t.long))
        assert (prec.sum(1)==200).all()
        if c:assert abs(prec.double()/2-u[:,:,1]).max()<1.e-9
        tables.append(((u[:,:,0]>=50).T,(prec>=100).T))
        del v,order
    ids,sha['evaluation_names']=tags(names,T.device)
    same,diff=controls(files,qs,gl.numpy(),Y.cpu().numpy())
    specs=[votes(w,a&b,ids) for a,b in tables]
    results=[]
    for i in (0,1):
        ok=tables[1-i][0]&tables[1-i][1]
        ok[:,ids[ids>=0]]=False
        results.append(compare(specs[i],specs[1-i],Y,w,ok,X,T,same,diff))
    z,ct,wrong=[t.stack(g) for g in zip(*results)]
    summary=report(z,ct,wrong,Y,maps['p376'][:,0])
    full=earlier(j,sha,'tail_specificity')
    assert summary['stable']==full['diagnostic_only']['joint']['all']['stable']['union']
    print(j,'matched',summary,flush=True)
    record('rival_redundancy',j,sha,ck,metrics,rows,ranks,L,Y,start,partition=info,word_kd=checks,
           diagnostic_only=summary,bootstrap_by_class=10000)


if __name__=='__main__':main(run)

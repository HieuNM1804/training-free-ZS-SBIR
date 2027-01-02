"""Do variations left after projecting away both FP vectors help separate adjacent hits?"""
from pair_language import *
from write_encode import pieces
from bilateral_diag import collapse
from direct_verify import replay
import torch.nn.functional as F


def desc(a):
    f,x,z=a
    u=F.normalize(f,dim=1)
    def tangent(v):
        return F.normalize((v-(v@u[:,:,None])*u[:,None]).flatten(1),dim=1).view_as(v)
    return u,tangent(x),tangent(z)


def load_pair(j,sha,f,h):
    log=earlier(j,sha,'write_encode')['checked']
    def one(k,u):
        name='writes_'+k+j+'.npy'
        sha[name]=verified((name,'write_encode'))
        assert sha[name]==log[k]['sha'] and sha[('ce_tokens' if k=='q' else 'photo')+j+'.npy']==log[k]['source']
        b=t.as_tensor(np.load(name,mmap_mode='c'),device='cuda')
        assert (b[:,0].sum(1)-u).abs().max()<2.e-4
        return desc((u,b[:,0],b[:,1]))
    return one('q',f),one('g',h)


def measure(x,y,perm):
    f,a,u=x
    h,b,v=y
    def axis(f,h):
        return F.normalize(h-(f*h).sum(1,True)*f,dim=1)
    r=axis(f,h)
    s=axis(h,f)
    def remove(x,d):
        q=x@d[:,:,None]
        return x-q*d[:,None],q.square().sum((1,2))
    def norm(x):
        return (x@x.mT).square().sum((1,2)).sqrt()
    def score(x,y,den=None):
        return (x@y.mT).square().sum((1,2))/(norm(x)*norm(y) if den is None else den)
    c,i=remove(a,r)
    d,k=remove(b,s)
    den=norm(c)*norm(d)
    z=score(c,d,den)
    ctrl=score(c,d.index_select(-1,perm),den)
    raw=score(remove(u,r)[0],remove(v,s)[0])
    sep=score(a,b)
    return t.stack([z,ctrl,raw,sep,i,k],1)


def subset(x,ix):
    return tuple(u[ix] for u in x)


def check(j,m,q,g,perm):
    _,photos,_,sketches,_=paths('sketchy_'+j)
    n=8
    a=np.linspace(0,len(sketches)-1,n,dtype=int).tolist()
    b=((np.linspace(0,len(photos)-1,n,dtype=int)+9)%len(photos)).tolist()
    def read(ds,ix):
        z=Images([ds[i] for i in ix])
        return desc(pieces(m,t.stack([z[k] for k in range(len(z))]).cuda()))
    def calc(ix,ig):
        return measure(read(sketches,ix),read(photos,ig),perm)
    base=measure(subset(q,a),subset(g,b),perm)
    solo=t.cat([calc([i],[k]) for i,k in zip(a,b)])
    together=calc(a,b)
    high=(q[0][a]@g[0].T).argmax(1).tolist()
    alt=calc(a+a[::-1]+a,b[::-1]+b[::-1]+high)
    repeat=calc(a[::-1]+a,b[::-1]+b)
    delta=t.stack([solo-base,together-base,alt[n:2*n].flip(0)-base,
                   repeat[:n].flip(0)-base,repeat[n:]-base]).abs().amax((0,1))
    # Independently construct the projection and feature covariance of each raw write table.
    f,x,_=subset(q,a)
    h,y,_=subset(g,b)
    U=t.linalg.qr(t.stack([f,h],2).double(),mode='reduced')[0]
    def covariance(x):
        m=x.double()-(x.double()@U)@U.mT
        return F.normalize((m.mT@m).flatten(1),dim=1)
    check=(covariance(x)*covariance(y)).sum(1)
    err=float(abs(check-base[:,0]).max())
    assert max(float(delta.max()),err)<2.e-4
    return dict(max_abs=delta.tolist(),explicit_covariance_error=err,pairs=n,tol=2.e-4)


KEYS=('pair','permuted','unweighted','own','sketch_on_photo','photo_on_sketch')


def evaluate(q,g,rank,hit,y,left,right,perm):
    n=len(hit)
    before=hit[:,left:right-1]
    after=hit[:,left+1:right]
    keep=(before&~after).any(1)&(after&~before).any(1)
    ix,col=t.where((before!=after)&keep[:,None])
    ok=before[ix,col]
    def process(ids):
        out=[]
        for i,k in zip(ix.split(2048),ids.split(2048)):
            out.append(measure(subset(q,i),subset(g,k),perm))
        return t.cat(out)
    p=process(rank[ix,left+col+(~ok).long()])
    r=process(rank[ix,left+col+ok.long()])
    assert t.isfinite(p).all() and t.isfinite(r).all()
    def balanced(a):
        return ((collapse(a[ok],ix[ok],n)+collapse(a[~ok],ix[~ok],n))[keep]/2).cpu().numpy()
    correct=balanced((p>r).float()*100+(p==r).float()*50)
    cl=y[keep].cpu().numpy()
    win={k:interval(a,cl) for k,a in zip(KEYS,correct.T)}
    effects={k:interval(correct[:,0]-a,cl) for k,a in zip(KEYS[1:],correct.T[1:])}
    raw=balanced(p-r)
    gap={k:interval(a,cl) for k,a in zip(KEYS,raw.T)}
    print(left,right,len(ix),len(cl),[round(z[0],3) for z in win.values()],flush=True)
    return dict(range=[left+1,right],queries=len(cl),excluded=n-len(cl),classes=len(np.unique(cl)),
                pairs=len(ix),positive_first=int(ok.sum()),win=win,delta=effects,gap=gap)


def run(j,m):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    prior=earlier(j,sha,'canvas_source')
    p=post(B.double(),T.double())
    scores={'fp':f@h.T,'p376':t.cat([post(x.double(),T.double())@p.T for x in Q.split(256)])}
    del p
    rows,ranks,metrics,maps,L,Y=grade(j,scores)
    scores.clear()
    for k in metrics:assert abs(np.subtract(metrics[k],prior['metrics'][k])).max()<1.e-6
    _,_,_,pi=labels(j)
    q,g=load_pair(j,sha,f,h)
    perm=t.tensor(np.random.default_rng(42).permutation(512),device='cuda')
    ck=check(j,m,q,g,perm)
    print(j,'check',ck,flush=True)
    reports={}
    for k in metrics:
        idx=t.cat([x.cuda().topk(1000).indices for x in ranks[k].split(512)])
        hit=L[idx]==Y[:,None]
        assert abs(float(hit[:,:100*int(j)].double().mean())*100-metrics[k][1])<1.e-6
        print(k,flush=True)
        reports[k]={str(lo+1):evaluate(q,g,pi[idx],hit,Y,lo,hi,perm) for lo,hi in [(0,200),(200,1000)]}
    record('write_covariance',j,sha,ck,metrics,rows,ranks,L,Y,start,reports=reports,bootstrap_by_class=10000)


if __name__=='__main__':main(run)

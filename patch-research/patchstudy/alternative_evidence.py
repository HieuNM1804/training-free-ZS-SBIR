"""Lexical and spherical evidence on disjoint supports, no gallery calibration."""
from direct_core import features,labels,post,evaluate,independent,init,save,t,np,interval
from second_order import compare,basis
from scipy.stats import hypergeom
from scipy.special import roots_jacobi
from torch.nn.functional import normalize
from math import log


def log_m(x):
    # x = squared concentration / 4. M = 0F1(;d/2;x), use the first 112 terms.
    z=t.ones_like(x)
    for i in range(111,0,-1):
        z=t.addcmul(t.ones((),dtype=x.dtype,device=x.device),z,x,value=1/(i*(255+i)))
    return z.log()


def exact(c):
    arg=(1+c)*(90**2/2)
    return log_m(arg.clamp_min(0))-2*log_m(c.new_tensor(90**2/4))


def quad():
    x,r=roots_jacobi(160,254.5,254.5)
    c=np.linspace(-1,1,1001)
    n=t.tensor(c,device='cuda')
    def logint(v):
        return np.log(np.exp(v[:,None]*x)@(r/r.sum()))
    oracle=logint(90*np.sqrt(2+2*c))-2*logint(np.array([90]))
    result=exact(n)
    e=float(np.max(abs(result.cpu().numpy()-oracle)))
    assert e<1e-9 and (result[1:]>result[:-1]).all()
    return dict(quad=e,limits=result[[0,500,-1]].tolist())


def pair(x,y,T):
    q,f=x.chunk(2,1)
    b,h=y.chunk(2,1)
    k=(len(T)*(post(q,T)@post(b,T).T)).log()
    s=exact(normalize(f)@normalize(h).T)
    return t.logaddexp(k,s)-log(2.)


def groups(a,y,cut):
    r=a['fp'][:,4]
    h=a['p376'][:,4]
    A=(r>cut)&(h==0)
    B=(h>cut)&(r==0)
    d={}
    for k,x in a.items():
        c=x[:,4]
        d[k]=dict(A=int((A&(c>cut)).sum()),B=int((B&(c>cut)).sum()),
                  a=interval(100.*(c>cut)[A],y[A]),b=interval(100.*(c>cut)[B],y[B]),
                  rescued=int(((h==0)&(c>cut)).sum()),broken=int(((h>cut)&(c==0)).sum()))
    return d


@t.inference_mode()
def run(j):
    F,H,Q,B,T,V,hashes=features(j)
    T,Q,B=[x.double() for x in (T,Q,B)]
    X,G=normalize(F.double()),normalize(H.double())
    _,scale=basis(T)
    names,L,Y,pi=labels(j)
    check=independent(lambda x,y:pair(x,y,T),t.cat([Q,F.double()],1),t.cat([B,H.double()],1))
    assert max(check['max_abs'])<1e-8
    check.update(quad())
    P=post(B,T)
    rows={}
    shifts=[]
    share=[]
    Z=normalize(B)
    for i in range(0,len(Y),512):
        sl=slice(i,i+512)
        f=F[sl]@H.T
        c=X[sl]@G.T
        K=(len(T)*(post(Q[sl],T)@P.T)).log()
        v=exact(c)
        d=exact(normalize(Q[sl])@Z.T)
        m=t.logaddexp(K,v)-log(2.)
        scores=dict(fp=f,p376=K,visual=v,product=K+v,maximum=t.maximum(K,v),
                    quadratic=t.logaddexp(K,(90**2/512)*c)-log(2.),
                    reader=t.logaddexp(K,d)-log(2.),fixed=K+scale*f.double(),
                    fixed2=K+(90**2/512)*f.double(),test=m)
        for k,s in scores.items():
            rows.setdefault(k,[]).append(evaluate(s[:,pi],L,Y[sl],j).cpu())
        if not i:
            ref=pair(t.cat([Q[:7],F[:7].double()],1),t.cat([B[:11],H[:11].double()],1),T)
            check['score']=float((m[:7,:11]-ref).abs().max())
            assert check['score']<1e-9
        # Evaluation-only rank agreement, contribution at top 200, never used in scores.
        orig=f[:,pi].argsort(dim=1,descending=True,stable=True)
        vis=v[:,pi].argsort(dim=1,descending=True,stable=True)
        shifts.append(t.stack([(orig!=vis).sum(1),(orig[:,:200]!=vis[:,:200]).sum(1),
                       (orig[:,0]!=vis[:,0]).long()],1))
        p=(v-K).sigmoid()
        top=m[:,pi].argsort(dim=1,descending=True,stable=True)[:,:200]
        w=p[:,pi].gather(1,top)
        share.append(t.stack([p.mean(1),w.mean(1),(w>.5).double().mean(1)],1))
    a={k:t.cat(v).double().numpy() for k,v in rows.items()}
    y=Y.cpu().numpy()
    cut=hypergeom.ppf(.95,len(L),np.bincount(L.cpu().numpy()),200)[y]
    out=compare(a,y)
    out.update(groups=groups(a,y,cut),check=check,inputs=hashes,device=t.cuda.get_device_name(),
               shifts=t.cat(shifts).sum(0).tolist(),peak=t.cuda.max_memory_allocated(),
               share=t.cat(share).mean(0).tolist())
    print(j,{k:[round(v[0],3),out['groups'][k]['A'],out['groups'][k]['B']] for k,v in out['metrics'].items()})
    print(j,check,out['shifts'],out['share'])
    save('alternative_evidence',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')

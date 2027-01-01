"""Transport within-image readout shifts to each shared word, then average exactly."""
from direct_core import features,labels,post,evaluate,independent,init,save,t,np,interval
from second_order import compare,basis
from scipy.stats import hypergeom
from gallery import paths
import torch.nn.functional as fn


def move(x,f):return fn.normalize(f-(x*f).sum(1,keepdim=True)*x)


def coeff(x,u,T):return (u@T.T)/(1+x@T.T)


def transported(q,p,qa,pb,x,y,u,v):
    z=q@p.T
    e=(u@v.T)-((qa@p.T)/z)*(x@v.T)-((q@pb.T)/z)*(u@y.T)+((qa@pb.T)/z)*((x@y.T)-1)
    return e


def expression(qf,bh,T,R,scale,inspect=False):
    R=fn.normalize(R)
    q,f=qf.chunk(2,1)
    g,h=bh.chunk(2,1)
    x,y,f,h=map(fn.normalize,(q,g,f,h))
    u,v=move(x,f),move(y,h)
    p,r=post(q,T),post(g,T)
    a,b=coeff(x,u,R),coeff(y,v,R)
    e=transported(p,r,p*a,r*b,x,y,u,v)
    if not inspect:return (p@r.T).log()+scale*e
    ux=u[:,None]-a[:,:,None]*(x[:,None]+R)
    vy=v[:,None]-b[:,:,None]*(y[:,None]+R)
    manual=t.einsum('nkd,mkd->nm',ux*p[:,:,None],vy*r[:,:,None])/(p@r.T)
    direct=u[:,None]-((u@y.T)/(1+x@y.T))[:,:,None]*(x[:,None]+y)
    closed=u@v.T-((u@y.T)*(x@v.T))/(1+x@y.T)
    err=[(manual-e).abs().max(),(ux.norm(dim=2)-1).abs().max(),(vy.norm(dim=2)-1).abs().max(),
         (ux*R).sum(2).abs().max(),(vy*R).sum(2).abs().max(),((direct*v).sum(2)-closed).abs().max()]
    assert max(err)<1e-9,err
    return [float(k) for k in err]


def source_r1(j,pi):
    _,g,_,q,_=paths('sketchy_'+j)
    photos={(p.parent.name,p.stem):i for i,p in enumerate(g)}
    actual=np.array([photos[(p.parent.name,p.stem.rsplit('-',1)[0])] for p in q])
    ids=np.unique(actual)
    c={p:np.array([k for k in ids if g[k].parent.name==p]) for p in {s.parent.name for s in g}}
    assert all(len(z)==100 for z in c.values())
    group=t.tensor(np.stack([c[p.parent.name] for p in q]),device=pi.device)
    inv=pi.argsort()
    return inv[t.tensor(actual,device=pi.device)],inv[group].sort(1).values


@t.inference_mode()
def run(j):
    F,H,Q,B,T,V,hashes=features(j)
    T,F,H,Q,B=[x.double() for x in (T,F,H,Q,B)]
    _,scale=basis(T)
    names,L,Y,pi=labels(j)
    perm=t.tensor(np.random.default_rng(42).permutation(len(T)),device=T.device)
    anchor=fn.normalize(T)
    R=anchor[perm]
    sf=t.cat([Q,F],1)
    bh=t.cat([B,H],1)
    check=independent(lambda x,y:expression(x,y,T,T,scale),sf,bh)
    check['text_norm_before']=float((T.norm(dim=1)-1).abs().max())
    check['text_norm_after']=float((anchor.norm(dim=1)-1).abs().max())
    assert max(check['max_abs'])<1e-9
    check['exact']=[expression(sf[:6],bh[:5],T,r,scale,True) for r in (T,R)]
    X,G,A,D=map(fn.normalize,(Q,B,F,H))
    S=move(X,A)
    V=move(G,D)
    p=post(B,T)
    r=p*coeff(G,V,anchor)
    sham=p*coeff(G,V,R)
    target,group=source_r1(j,pi)
    rows={}
    deviation=[]
    for i in range(0,len(Y),512):
        sl=slice(i,i+512)
        x,f,u=X[sl],A[sl],S[sl]
        q=post(Q[sl],T)
        K=(q@p.T).log()
        fp=F[sl]@H.T
        e=transported(q,p,q*coeff(x,u,anchor),r,x,G,u,V)
        fake=transported(q,p,q*coeff(x,u,R),sham,x,G,u,V)
        plain=u@V.T
        direct=plain-((u@G.T)*(x@V.T))/(1+x@G.T)
        assert e.abs().max()<1+1e-8
        score=dict(fp=fp,p376=K,add=K+scale*fp,test=K+scale*e,perm=K+scale*fake,
             difference=K+scale*(fn.normalize(f-x)@fn.normalize(D-G).T),
             ambient=K+scale*plain,arc=K+scale*direct,alone=e)
        deviation.append(t.stack([(e-fake).abs().mean(1),(e-plain).abs().mean(1),
                                   (e-fp).abs().mean(1),(e-direct).abs().mean(1)],1))
        for k,s in score.items():
            z=s[:,pi]
            base=evaluate(z,L,Y[sl],j)
            idx=group[sl]
            winner=idx.gather(1,z.gather(1,idx).argmax(1,keepdim=True)).flatten()
            h=100.*(winner==target[sl])
            rows.setdefault(k,[]).append(t.cat([base,h[:,None]],1).cpu())
        if not i:
            check['score']=float((score['test'][:6,:5]-expression(sf[:6],bh[:5],T,T,scale)).abs().max())
            assert check['score']<1e-9
    a={k:t.cat(v).double().numpy() for k,v in rows.items()}
    y=Y.cpu().numpy()
    out=compare({k:v[:,:6] for k,v in a.items()},y)
    out['source']={k:[float(v[:,6].mean()),interval(a['test'][:,6]-v[:,6],y)] for k,v in a.items()}
    th=hypergeom.ppf(.95,len(L),np.bincount(L.cpu().numpy()),200)[y]
    good=(a['fp'][:,4]>th)&(a['p376'][:,4]==0)
    lost=a['p376'][:,4]>th
    out['counts']={k:[int(((v[:,4]>0)&good).sum()),int(((v[:,4]>th)&good).sum()),
                      int(((v[:,4]==0)&lost).sum())] for k,v in a.items()}
    out.update(inputs=hashes,scale=float(scale),check=check,device=t.cuda.get_device_name(),
               peak=t.cuda.max_memory_allocated(),deviation=t.cat(deviation).mean(0).tolist())
    print(j,{k:[round(v[0],3),round(out['source'][k][0],3)] for k,v in out['metrics'].items()},out['counts'])
    save('readout_transport',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')

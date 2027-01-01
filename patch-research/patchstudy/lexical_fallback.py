"""Test whether lexical self-coincidence is a useful query-local threshold."""
from direct_core import features,labels,post,init,save,t,np,interval,independent
from core_competition import core
from second_order import compare
from ranking_depth import measure
from scipy.stats import hypergeom
from torch.nn.functional import normalize


def blend(K,C,H):return (K.square()+H*C)/(K+H)


def shape(q,p,mask):
    k=q@p.T
    c=q[:,mask]@normalize(p[:,mask],p=1).T
    h=q.square().sum(1,keepdim=True)
    return blend(k,c,h)


def diag(z,valid,strong):
    total=(z*valid).sum(1)
    early=z.gather(1,strong).sum(1)
    n=valid.sum(1)
    return t.stack([early/100,(total-early)/(n-100),(z.sum(1)-total)/(z.size(1)-n)],1)


def auc(z,valid,strong):
    # Average ties. Each row compares 100 FP-high positives with remaining positives.
    n=valid.sum(1)
    ix=z.masked_fill(~valid,t.inf).argsort(dim=1,stable=True)[:,:int(n.max())]
    r=z.gather(1,ix)
    a=z.gather(1,strong)
    keep=valid.gather(1,ix)
    r=r.masked_fill(~keep,t.inf)
    lo=t.searchsorted(r,a)
    hi=t.searchsorted(r,a,right=True)
    return (((lo+hi).double()/2).sum(1)-5000)/(100*(n-100))


@t.inference_mode()
def run(j):
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    _,mask=core(T.device)
    check=independent(lambda q,b:shape(post(q.double(),T),post(b.double(),T),mask),Q,B)
    assert max(check['max_abs'])<1e-9
    names,L,Y,pi=labels(j)
    p=post(B.double(),T)
    r=normalize(p[:,mask],p=1)
    g=p.square().sum(1)
    rows={}
    stats=[]
    errors=[]
    check.update(affected=0,changed_pairs=0,max_fraction=0.,verified_auc=0.)
    for i in range(0,len(Y),384):
        sl=slice(i,i+384)
        q=post(Q[sl].double(),T)
        h=q.square().sum(1,keepdim=True)
        k=q@p.T
        c=q[:,mask]@r.T
        f=F[sl]@H.T
        w=k/(k+h)
        test=blend(k,c,h)
        assert (test-w*k-(1-w)*c).abs().max()<1e-12
        scores=dict(fp=f,p376=k,C=c,test=test,equal=(k+c)/2,reverse=blend(k,c,h)+(2*w-1)*(c-k),
                    uniform=blend(k,c,1/len(T)),photo=blend(k,c,g),hard=t.where(k>=h,k,c))
        for name,s in scores.items():
            a,_=measure(s[:,pi],L,Y[sl],False)
            rows.setdefault(name,[]).append(a)
        valid=Y[sl,None]==L[None]
        strong=f[:,pi].masked_fill(~valid,-t.inf).argsort(dim=1,descending=True,stable=True)[:,:100]
        a=auc(k[:,pi],valid,strong)
        b=auc((k/h)[:,pi],valid,strong)
        errors.append((a-b).abs().max())
        for jx in t.nonzero(a!=b).flatten().tolist():
            e=strong[jx]
            rest=valid[jx].clone()
            rest[e]=False
            m=k[jx,pi]
            t1=m[e,None]
            t2=m[None,rest]
            t3=h[jx]
            original=t.sign(t1-t2)
            rescaled=t.sign(t1/t3-t2/t3)
            bad=original!=rescaled
            assert bad.any()
            relative=float(((t1-t2).abs()/t.maximum(t1,t2))[bad].max())
            assert relative<=8*t.finfo(t.float64).eps,relative
            check['affected']+=1
            check['changed_pairs']+=int(bad.sum())
            check['max_fraction']=max(check['max_fraction'],relative)
            err=max(float((a[jx]-(original+1).mean()/2).abs()),
                    float((b[jx]-(rescaled+1).mean()/2).abs()))
            check['verified_auc']=max(err,check['verified_auc'])
            assert err<1e-12
        tests=[w,k>=h,k>=1/len(T),k.square()+2*h*k<h*c]
        stats.append(t.cat([*[diag(x[:,pi].double(),valid,strong) for x in tests],a[:,None],h],1).cpu())
    check['auc_error']=float(t.stack(errors).max())
    print('order precision',j,check)

    y=Y.cpu().numpy()
    a={k:t.cat(v).numpy() for k,v in rows.items()}
    z=compare({k:v[:,[int(j)-1,int(j)+1,4,5,11]] for k,v in a.items()},y)
    z['depth']={k:[interval((a['test']-v)[:,i],y) for i in [0,1,8,9]] for k,v in a.items() if k!='test'}
    table=t.cat(stats).numpy()
    measures={}
    for n,col in enumerate(['weight','self','uniform','inverse']):
        e,l,m=table[:,3*n:3*n+3].T
        measures[col]=dict(early=interval(e*100,y),late=interval(l*100,y),neg=interval(m*100,y),
                           balanced=interval((1+e-l)*50,y))
    bal=(table[:,3]-table[:,4]-table[:,6]+table[:,7])*50
    measures['advantage']=interval(bal,y)
    measures['auc']=interval(table[:,12]*100,y)
    measures['self_quantiles']=np.quantile(table[:,13],[.05,.25,.5,.75,.95]).tolist()
    print(j,{k:round(x[0],3) for k,x in z['metrics'].items()},measures['advantage'],measures['auc'])
    z.update(inputs=hashes,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated(),
             check=check,measures=measures)
    save('lexical_fallback',j,z)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')

"""Each photo proposes one optional name to compete with a fixed public core."""
from direct_core import features,labels,post,init,save,t,np,interval,independent
from core_competition import core
from second_order import compare
from ranking_depth import measure
from scipy.stats import hypergeom


def distribution(p,mask,k='test'):
    c=p[:,mask]
    d=p[:,~mask]
    b=c.sum(1,keepdim=True)
    r=d.square()/(b+d)
    total=r.sum(1,keepdim=True)
    if k=='mass':
        r=d*(total/d.sum(1,keepdim=True))
    elif k=='sharp':
        r=d.square()
        r=r*(total/r.sum(1,keepdim=True))
    elif k=='max':
        v,i=d.max(1,keepdim=True)
        total=v/(b+v)
        r=t.zeros_like(d).scatter_(1,i,total)
    elif k=='C':
        total=t.zeros_like(b)
        r=t.zeros_like(d)
    else:assert k=='test'
    out=t.empty_like(p)
    out[:,mask]=c*((1-total)/b)
    out[:,~mask]=r
    return out


def scores(q,p,mask):
    return q@distribution(p,mask).T


def explicit(q,p,mask):
    # Direct expectation over all optional singleton menus, including the chance of a core proposal.
    z=[]
    for a in q:
        u=(a[mask]*p[:,mask]).sum(1)
        b=p[:,mask].sum(1)
        d=p[:,~mask]
        v=a[~mask]
        z.append(u+((u[:,None]+v*d)/(b[:,None]+d)*d).sum(1))
    return t.stack(z)


@t.inference_mode()
def run(j):
    F,H,Q,B,T,V,hashes=features(j)
    ids,mask=core(T.device)
    random=t.tensor(np.random.default_rng(42).permutation(mask.cpu().numpy()),device=T.device)
    T=T.double()
    fn=lambda x,y:scores(post(x.double(),T),post(y.double(),T),mask)
    check=independent(fn,Q,B)
    P=post(B.double(),T)
    q=post(Q[:8].double(),T)
    check['expectation']=float((scores(q,P[:11],mask)-explicit(q,P[:11],mask)).abs().max())
    assert max(check['max_abs']+[check['expectation']])<1e-10
    names,L,Y,pi=labels(j)
    out={}
    totals=[]
    # One photo table per iteration. No cross-image state.
    for key in ('fp','p376','test','mass','sharp','max','C','sketch','random'):
        if key in ('p376','sketch','fp'):R=P
        else:
            R=t.empty_like(P)
            for i in range(0,len(P),512):
                sl=slice(i,i+512)
                R[sl]=distribution(P[sl],random if key=='random' else mask,'test' if key=='random' else key)
        err=float((R.sum(1)-1).abs().max())
        assert err<1e-10 and R.min()>=0
        check[key]=err
        if key in ('p376','test','mass','sharp','max'):
            totals.append(R[:,~mask].sum(1).cpu())
        values=[]
        for i in range(0,len(Y),512):
            sl=slice(i,i+512)
            if key=='fp':
                s=F[sl]@H.T
            else:
                q=post(Q[sl].double(),T)
                if key=='sketch':q=distribution(q,mask)
                s=q@R.T
            v,_=measure(s[:,pi],L,Y[sl],False)
            values.append(v)
        out[key]=t.cat(values).numpy()
        print(j,key,np.round(out[key].mean(0)[:4],3).tolist())
        del R

    y=Y.cpu().numpy()
    th=hypergeom.ppf(.95,len(L),np.bincount(L.cpu().numpy()),200)[y]
    a={k:v[:,[int(j)-1,int(j)+1,4,5,11]] for k,v in out.items()}
    for z in a.values():
        assert np.max(abs(z[:,4]-np.rint(z[:,4])))<1e-9
        z[:,4]=np.rint(z[:,4])
    z=compare(a,y)
    high=(a['fp'][:,4]>th)&(a['p376'][:,4]==0)
    low=(a['p376'][:,4]>th)&(a['fp'][:,4]==0)
    assert [int(high.sum()),int(low.sum())]==([217,51] if j=='1' else [161,91])
    z['groups']={k:[int(((v[:,4]>th)&m).sum()) for m in (high,low)] for k,v in a.items()}
    z['depth']={k:[interval((out['test']-v)[:,i],y) for i in [0,1,8,9]] for k,v in out.items() if k!='test'}
    mass=t.stack(totals)
    check['mass_err']=float((mass[1:4]-mass[1:2]).abs().max())
    assert check['mass_err']<1e-10
    z.update(inputs=hashes,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated(),check=check,
             mass=np.quantile(mass.numpy(),[.05,.25,.5,.75,.95],axis=1).T.tolist())
    save('optional_names',j,z)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')

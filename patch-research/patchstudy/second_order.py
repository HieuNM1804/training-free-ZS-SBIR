"""Replace the quadratic cross-term, controlling for an additive visual score."""
from direct_core import features,labels,post,evaluate,independent,summarize,interval,init,save,t,np
import math


def basis(T):
    R=T-T.mean(0)
    C=(R.T@R)*(90**2/len(T))
    return C,C.trace()/T.size(1)


def rotate(C):
    rng=t.Generator(device=C.device).manual_seed(42)
    R=t.linalg.qr(t.randn(C.shape,generator=rng,device=C.device,dtype=C.dtype)).Q
    return R@C@R.T


def compare(arr,y,ref='test'):
    out=summarize(arr,y,ref)
    # Store proposal minus comparator.
    out['delta']={k:[interval(arr[ref][:,i]-v[:,i],y) for i in (0,1,2,3,4)] for k,v in arr.items() if k!=ref}
    del out['vs']
    return out


def identity(Q,B,F,H,T,C,scale):
    N=len(T)
    def score(q,p):
        x,f=q.chunk(2,1)
        y,h=p.chunk(2,1)
        return (N*(post(x,T)@post(y,T).T)).log()-(x@C)@y.T+scale*f@h.T
    check=independent(score,t.cat([Q,F],1),t.cat([B,H],1))
    def A(q):return (90*q@T.T).logsumexp(-1)-math.log(N)
    a,b=Q[:9],B[:9]
    log=(N*(post(a,T)@post(b,T).T)).log()
    check['log']=float((log-(A(a[:,None]+b[None])-A(a)[:,None]-A(b)[None])).abs().max())
    assert check['log']<1e-9 and max(check['max_abs'])<1e-9
    return check


@t.inference_mode()
def run(j):
    F,H,Q,B,T,V,hashes=features(j)
    F,H,Q,B,T=[x.double() for x in (F,H,Q,B,T)]
    names,L,Y,pi=labels(j)
    C,scale=basis(T)
    check=identity(Q,B,F,H,T,C,scale)
    sham=rotate(C)
    P=post(B,T)
    rows={}
    for i in range(0,len(Y),512):
        sl=slice(i,i+512)
        q,f=Q[sl],F[sl]
        K=(len(T)*(post(q,T)@P.T)).log()
        fp=f@H.T
        D=(q@C)@B.T
        alt=scale*fp
        scores=dict(fp=fp,p376=K,test=K-D+alt,add=K+alt,remove=K-D,
            isotropic=K-D+scale*(q@B.T),reader=K-D+(f@C)@H.T,random=K-(q@sham)@B.T+alt)
        for k,s in scores.items():
            rows.setdefault(k,[]).append(evaluate(s[:,pi],L,Y[sl],j).cpu())
    a={k:t.cat(v).double().numpy() for k,v in rows.items()}
    d=compare(a,Y.cpu().numpy())
    d.update(check=check,scale=float(scale),device=t.cuda.get_device_name(),inputs=hashes,
             peak=t.cuda.max_memory_allocated())
    assert abs(d['metrics']['fp'][0]-[69.159,64.692][int(j)-1])<.003
    print(j,float(scale),{k:np.round(v[:4],3).tolist() for k,v in d['metrics'].items()})
    save('second_order',j,d)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')

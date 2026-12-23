from .role_ztrace import io,t,nt,normalize,metric,np,charges
from .role_b1inverse import pv,source
from pathlib import Path
import os
@t.inference_mode()
def run():
    io.setup();t.set_num_threads(2);r,c=nt.cached();B=Path(__file__).stem.endswith('_b');k='B' if B else 'N'
    T=c['W' if B else 'N'].cuda();G=c['g'].cuda();q,p=[(100*(c[j].cuda()@v.T)).softmax(1) for j,v in zip(('q','g'),T)]
    X,Y=q,p
    if B:
        m=pv.rebuild(*c['W']);a=source(m,c['q'].cuda()).softmax(1);q=a.float();X=pv.query(m,c['q'].cuda(),601,30.);Y=G
    U=normalize(T[1]-T[1].mean(0),dim=1)
    V=U[np.random.default_rng(42).permutation(len(U))]
    H=p*(((p@U)@U.T)-((p@V)@V.T))
    bucket=(100*p.amax(1)).floor().double()
    g=t.from_numpy(r['g']).cuda();s=t.from_numpy(r['s']).cuda();y=g[s]
    sums=t.zeros(25,6,device='cuda',dtype=t.double);err=[]
    for i in range(0,len(q),64):
        h=slice(i,i+64);v=X[h]@Y.T;w=charges(v,y[h],s[h],g)[0][0]
        err.append((w.sum(-1)+t.from_numpy(r[k][h,0]).cuda()-1).abs().max().item())
        u=v.double() if B else v.double().log();eps=.0001 if B else .01
        key=u+256*bucket;good=(y[h,None]==g)
        z,idx=key.masked_fill(good,t.inf).sort(1)
        l=t.searchsorted(z,key);j=t.searchsorted(z,key,right=True)
        lo=idx.gather(1,(l-1).clamp_min(0));hi=idx.gather(1,j.clamp_max(len(g)-1))
        ok=good&(l>0)&(l==j)&(z.gather(1,j)-key<=eps)&(key-key.gather(1,lo)<=eps)
        val=(q[h]@H.T)/((q[h]@p.T) if B else v)
        a=w*ok
        x=t.stack([w,a,a*val,a*val.gather(1,lo),a*val.gather(1,hi),a*(val>val.gather(1,hi))],2).sum(1)
        sums.index_add_(0,y[h].long(),x)
    print(k,sums.sum(0),max(err))
    np.savez_compressed(io.OUT/(Path(__file__).stem+'.npz'),sums=sums.cpu().numpy(),err=max(err),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),ev=io.sha(metric.evaluate.__file__),dev=os.environ['CUDA_VISIBLE_DEVICES'])
if __name__=='__main__':run()

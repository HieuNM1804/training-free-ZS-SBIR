"""Ext-1. Use labels only after retrieval. Each score is native to its baseline."""
from .role_ztrace import io,t,np,metric,nt,wb,states
from .role_b1inverse import pv
from pathlib import Path
import os

@t.inference_mode()
def run():
    tag=Path(__file__).stem;B=tag=='role_bmated'
    reader=wb.setup();r,c=nt.cached();t.set_num_threads(2)
    X,hx=states(reader.visual,c,0);Y,hy=states(reader.visual,c,1)
    g=t.from_numpy(r['g']).long();y=g[r['s']];n=len(g);q=len(y)
    assert (n,q)==(17100,14179)
    if B:m=pv.rebuild(*c['W'])
    else:D,F=c['N'].cuda()
    out={}
    for key in ('B','V') if B else ('N','V'):
        def encode(a,side):
            a=a.contiguous()
            if key=='V':return a
            if key=='B':return a if side else pv.query(m,a,601,30.)
            return (100*(a@(F if side else D).T)).softmax(1)
        rng=np.random.default_rng(42);j=np.unique(r['s']);pick=np.array([rng.choice(np.flatnonzero(r['s']==i)) for i in j])
        assert len(j)==2500 and np.all(np.bincount(r['g'][j])==100)
        for k in ([20,22,23,24] if key=='V' else [24]):
            Q=t.cat([encode(z,0) for z in X[:,k].split(64)])
            H=encode(Y[j,k],1);G=Q[pick];a=[]
            for l in range(0,q,64):
                h=slice(l,l+64);pair=[]
                for mat in (G,H):
                    raw=(Q[h]@mat.T).cpu();keep=t.from_numpy(j[None,:]!=r['s'][h,None]);v=raw[keep].reshape(len(raw),2499)
                    truth=(g[j]==y[h,None])[keep].reshape(v.shape)
                    idx=((v+1)*.5).topk(2499,1).indices
                    pos=truth.gather(1,idx);assert (pos.sum(1)==99).all()
                    pair.append(((pos.cumsum(1)/t.arange(1,2500))*pos).sum(1)/99)
                a.append(t.stack(pair,1))
            a=t.cat(a).numpy();print(key,k,a.mean(0),flush=True);out[key+str(k)]=a
    np.savez_compressed(io.OUT/(tag+'.npz'),**out,pick=pick,x=hx,y=hy,code=io.sha(__file__),base=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'])
if __name__=='__main__':run()

"""Ext-1. Use labels only after retrieval. Each score is native to its baseline."""
from .role_ztrace import io,t,np,metric,nt,wb,states
from .role_b1inverse import pv
from pathlib import Path
import os

@t.inference_mode()
def run():
    tag=Path(__file__).stem;B=tag=='role_bcrosswrite'
    reader=wb.setup();r,c=nt.cached();t.set_num_threads(2)
    X,hx=states(reader.visual,c,0);Y,hy=states(reader.visual,c,1)
    g=t.from_numpy(r['g']).long();y=g[r['s']];n=len(g);q=len(y)
    assert (n,q)==(17100,14179)
    rng=np.random.default_rng(42);j=np.unique(r['s']);pick=np.array([rng.choice(np.flatnonzero(r['s']==i)) for i in j])
    out={}
    for k in (22,23):
        for a in (22,23):
            Q=X[:,k].contiguous();G=(X[pick,a] if B else Y[j,a]).contiguous();rows=[]
            for l in range(0,q,64):
                h=slice(l,l+64);raw=(Q[h]@G.T).cpu();keep=t.from_numpy(j[None,:]!=r['s'][h,None]);v=raw[keep].reshape(len(raw),2499)
                truth=(g[j]==y[h,None])[keep].reshape(v.shape)
                idx=((v+1)*.5).topk(2499,1).indices
                pos=truth.gather(1,idx);assert (pos.sum(1)==99).all()
                ap=((pos.cumsum(1)/t.arange(1,2500))*pos).sum(1)/99
                yes=v[truth].reshape(-1,99);no=v[~truth].reshape(-1,2400).sort(1).values
                auc=(t.searchsorted(no,yes)+t.searchsorted(no,yes,right=True)).float().mean(1)/4800
                rows.append(t.stack((ap,auc),1))
            out[str(k)+str(a)]=t.cat(rows).numpy();print(k,a,out[str(k)+str(a)].mean(0),flush=True)
    np.savez_compressed(io.OUT/(tag+'.npz'),**out,pick=pick,x=hx,y=hy,code=io.sha(__file__),base=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'])
if __name__=='__main__':run()

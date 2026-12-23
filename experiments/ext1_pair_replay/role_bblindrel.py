"""Predict loss from disjoint relative coordinates. No photos or labels read."""
from pathlib import Path
import os
from .role_b1inverse import source,pv,io,t,np,nt,normalize

def predict(x,F,a,h,perm):
    v=F[a];mu=v.mean(0);T=F[h]
    centered=v-mu
    cov=centered.T@centered
    den=(T*(T@cov)).sum(1).clamp_min(1e-20).sqrt()
    T=T/den[:,None];rows=[]
    for b in x.split(512):
        l=b[:,a];l=normalize(l-l.mean(1,True),dim=1)
        y=(l@centered)@T.T
        sh=(l@centered[perm])@T.T
        rows.append(t.stack([y.amax(1),sh.amax(1)],1))
    return t.cat(rows)

@t.inference_mode()
def run(tag):
    io.setup();t.set_num_threads(2);r,c=nt.cached();D={}
    for k in ('BW' if tag=='role_bblindrel' else 'N'):
        A,F=c['W' if k=='B' else k].cuda();X=c['q'].cuda()
        L=source(pv.rebuild(*c['W']),X).float() if k=='B' else 100*(X@A.T)
        for seed in (43,44):
            rng=np.random.default_rng(42);z=np.random.default_rng(seed).permutation(len(A))%16;rows=[]
            for i in range(16):
                a,h=[t.from_numpy(np.flatnonzero(q)).cuda() for q in (z!=i,z==i)]
                perm=t.from_numpy(rng.permutation(len(a))).cuda()
                val=predict(L,F,a,h,perm)
                x=L[:32].clone();x[:,h]=t.nan
                assert t.allclose(predict(x,F,a,h,perm),val[:32],atol=1e-5)
                if i==0:
                    M=F[h[:8]]@F[a].T
                    raw=normalize(M-M.mean(1,True),dim=1)
                    x=x[:,a];true=normalize(x-x.mean(1,True),dim=1)@raw.T
                    y=predict(L[:32],F,a,h[:8],perm)
                    assert t.allclose(true.amax(1),y[:,0],atol=1e-5)
                rows.append(t.cat([L[:,h].amax(1,True),val],1))
            D[k+str(seed)]=t.stack(rows,1).cpu().numpy();print(k,seed,flush=True)
    np.savez_compressed(io.OUT/(tag+'.npz'),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),ck=io.visual.CHECKPOINT_SHA,**D)
if __name__=='__main__':run(Path(__file__).stem)

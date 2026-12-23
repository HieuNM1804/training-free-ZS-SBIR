from pathlib import Path
import os
from .role_b1inverse import source,pv,io,t,np,nt,normalize
from . import role_writebind as wb

@t.inference_mode()
def run(tag):
    reader=wb.setup();ref,c=nt.cached();v=reader.visual;D={}
    path=io.META/'trace601_q.pt';old=np.load(io.OUT/'role_b1trace.npz');assert old['states']==io.sha(path)
    states=t.load(path,mmap=True,weights_only=True)
    pre,post=[t.cat([normalize(v.ln_post(a.cuda())@v.proj,dim=-1) for a in states[:,k].split(64)]) for k in [23,24]]
    assert t.equal(post,c['q'].cuda())
    for k in ('BW' if tag=='role_bwritepredict' else 'N'):
        if k=='B':
            m=pv.rebuild(*c['W']);P,L=[source(m,x) for x in [pre,post]]
        else:
            A=c[k][0].cuda();P,L=[100*(x@A.T) for x in [pre,post]]
        X=L-L.mean(1,True);Y=P-P.mean(1,True);R=X*((X*Y).sum(1,True)/X.square().sum(1,True))-Y
        for seed in (43,44):
            z=np.random.default_rng(seed).permutation(L.shape[1])%16;rows=[]
            for i in range(16):
                h=t.from_numpy(np.flatnonzero(z==i)).cuda();w,b=L[:,h].max(1);ix=h[b]
                rows.append(t.stack([w,R.gather(1,ix[:,None])[:,0]],1))
            D[k+str(seed)]=t.stack(rows,1).cpu().numpy();print(k,seed,flush=True)
    np.savez_compressed(io.OUT/(tag+'.npz'),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),ck=io.visual.CHECKPOINT_SHA,states=old['states'],**D)
if __name__=='__main__':run(Path(__file__).stem)

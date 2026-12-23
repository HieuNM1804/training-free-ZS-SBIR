"""Full-query attribution by recall with stable original ranked lists."""
from pathlib import Path
from .radial import io,torch as t,np,metric
from . import native_ties as nt,refine_measure as rm,role_angular as ang

@t.inference_mode()
def run():
    io.setup();t.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    assert io.sha(ck)==r['ck'];q,p=io.paths()
    A=ang.extract(ck,q,c['q']);B=ang.extract(ck,p,c['g'])
    g=t.from_numpy(r['g']).long();y=g[r['s']];N=len(g);M=g.bincount();assert (len(y),N)==(14179,17100)
    arr=[];err=0.
    for text in (True,False):
        prev=None
        for i in (1,2):
            Q,G=[rm.embed(v,h,mu,False) for v,h in zip((A[i],B[i]),T)] if text else (A[i],B[i]);rows=[]
            for l in range(0,len(y),64):
                sl=slice(l,l+64);v=(Q[sl]@G.T).cpu();a=metric.evaluate.batched_metrics(v,y[sl],g,0,100)
                order=((v+1)*.5).clamp(min=t.finfo(v.dtype).eps,max=1.).topk(N,1,sorted=True).indices
                hit=g[order]==y[sl,None];u,h=hit.nonzero(as_tuple=True);m=M[y[sl]]
                j=h.double()+1;k=(hit.cumsum(1)[u,h]).double()
                err=max(err,float((t.zeros(len(m),dtype=t.float64).index_add_(0,u,k/j)/m-a[:,0]).abs().max()));assert err<1e-6
                rows.append(j-k)
            del Q,G
            F=t.cat(rows);print(text,i,len(F),err,flush=True)
            if i==1:prev=F;continue
            m=M[y];u=t.arange(len(y)).repeat_interleave(m);k=t.arange(1,len(u)+1)-(m.cumsum(0)-m)[u]
            b=((4*k-2)//m[u]).long();idx=4*y[u]+b
            d=(prev-F)*k/((k+prev)*(k+F));assert (d-(k/(k+F)-k/(k+prev))).abs().max()<1e-10
            val=t.stack([k/(k+prev),k/(k+F),d.clamp_min(0),d.clamp_max(0),(prev-F)/(N-m[u]),(prev>F).double(),(prev<F).double(),prev,F,t.ones_like(F)],1)
            arr.append(t.zeros(100,val.size(1),dtype=t.float64).index_add_(0,idx,val/m[u,None]).reshape(25,4,-1).numpy())
    np.savez_compressed(io.OUT/'role_frontier.npz',a=arr,n=y.bincount().numpy(),err=err,ck=io.sha(ck),code=io.sha(__file__),rm=io.sha(rm.__file__),ang=io.sha(ang.__file__),ref=io.sha(io.OUT/'native_support.npz'),gpu=t.cuda.get_device_name())
if __name__=='__main__':run()

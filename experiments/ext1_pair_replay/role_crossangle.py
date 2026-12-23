"""Post-hoc factorial test. Native photos and RGB sketch inputs are unchanged."""
from pathlib import Path
import hashlib
from .radial import io,torch,np,metric
from . import native_ties as nt,refine_measure as rm,role_angular as ang

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    assert io.sha(ck)==r['ck'];X=ang.extract(ck,io.paths()[0],c['q'])[1:]
    G=rm.embed(c['g'].cuda(),T[1],mu,False)
    def sd(x):
        z=100*x.double()@T[0].double().T;p=mu.double()/mu.double().sum()
        return ((z-(z@p)[:,None]).square()@p).sqrt()
    a,b=[torch.cat([sd(u) for u in v.split(128)]) for v in X];f=(b/a)[:,None].float()
    S=ang.retrieval([X[0],X[0]*f,X[1]/f,X[1]],T,mu,G)
    g=torch.as_tensor(r['g'],dtype=torch.long);s=torch.as_tensor(r['s'],dtype=torch.long);y=g[s]
    same=(g[None]==y[:,None])&(torch.bincount(s,minlength=len(g))[None]>0)
    assert (same.sum(1)==100).all();same.scatter_(1,s[:,None],False);assert (same.sum(1)==99).all()
    def audit(v):
        m=torch.cat([metric.evaluate.batched_metrics(u,k,g,0,100) for u,k in zip(v.split(64),y.split(64))]).double()
        d=v.gather(1,s[:,None])-v[same].reshape(len(v),99)
        return torch.cat([m,(d.sign().double().mean(1,keepdim=True)+1)/2],1)
    H=torch.stack(list(map(audit,S)),1);assert H.isfinite().all()
    rows=[]
    for k in range(25):
        t=H[y==k];d=t[:,:3,0]-t[:,3:,0];rows.append(torch.cat([t.new_tensor([len(t)]),t.sum(0).flatten(),d.clamp_min(0).sum(0),d.clamp_max(0).sum(0)]))
    np.savez_compressed(io.OUT/'role_crossangle.npz',h=torch.stack(rows).numpy(),code=io.sha(__file__),ck=io.sha(ck),ang=io.sha(ang.__file__),gpu=torch.cuda.get_device_name(),ref=hashlib.sha256(H[:,-1,:2].numpy().astype('<f8').tobytes()).hexdigest())
if __name__=='__main__':run()

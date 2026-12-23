"""Ext-1 AP attribution across three archived rankings. No new retrieval rule."""
import torch,numpy as np
from torch.nn.functional import normalize
from .head_pairs import io,freeze
from . import ref_bilinear as bl
from experiments.ext1_visual_error_audit.audit import order

@torch.inference_mode()
def run():
    io.setup();m,f,log=bl.messages('sketch');g=freeze.source('photo')[0]['visual'].cuda();p=normalize(bl.signed_root(g))
    _,gl,src=io.labels();ids,index=src.unique(return_inverse=True);y=gl[src].numpy();gl=gl.numpy();index=index.numpy()
    q=np.empty((3,len(y),len(gl)),dtype='f');r=np.empty_like(q,dtype='i2')
    for i in range(0,len(src),64):
        sl=slice(i,i+64);t=m[sl];a=normalize(bl.signed_root(t.transpose(1,2)@t).flatten(1)).view(-1,512,512)
        full=torch.cat([((a@z.T)*z.T).sum(1) for z in p.split(1024)],1)
        for b,s in enumerate([f[sl]@g.T,(normalize(bl.signed_root(f[sl]))@p.T).square(),full]):
            r[b,sl]=order(s).numpy();q[b,sl]=s.cpu().numpy()
    photo=torch.cat([order(t@g.T) for t in g[ids.cuda()].split(64)]).numpy()
    pool=[np.where(index==i)[0] for i in range(len(ids))]
    masks=[np.where(gl==i)[0] for i in range(25)]
    out=np.zeros((2,3,len(y),17),np.float32);flow=np.zeros((2,3,len(y),3,2),np.float32)
    for h,seed in enumerate([142,143]):
        gen=np.random.default_rng(seed);k=2048
        for i,c in enumerate(y):
            j=index[i];draw=pool[j];draw=draw[draw!=i];pos=masks[c]
            for b in range(3):
                rr=r[b,i];neg=rr.argsort();neg=neg[gl[neg]!=c]
                rp=rr[pos];n=np.searchsorted(rr[neg],rp);w=n/rp/len(pos);loss=w.sum()
                if not loss:continue
                z=gen.choice(len(pos),size=k,p=w/loss);a=pos[z];u=neg[gen.integers(n[z])]
                assert (rr[u]<rr[a]).all()
                if len(draw):
                    other=gen.choice(draw,size=k)
                    ok=r[:,other,a]<r[:,other,u]
                    group=8*(photo[j,a]<photo[j,u])+np.array([1,2,4])@ok
                    out[h,b,i]=np.bincount(group,minlength=17)*(loss/k)
                else:out[h,b,i,16]=loss
                fixed=r[:,i,a]<r[:,i,u]
                wide=q[b,i,u].astype(float)-q[b,i,a]>.001
                flow[h,b,i,:,0]=fixed.mean(1)*loss
                flow[h,b,i,:,1]=(fixed&wide).mean(1)*loss
            if i%3000==0:print(h,i,flush=True)
    print(out.sum(-1).mean(-1),flow.mean(2))
    np.savez_compressed(io.OUT/'reloss.npz',x=out,flow=flow,cache=log['sha256'],code=io.sha(__file__),bl=io.sha(bl.__file__),ref=io.sha(io.OUT/'coverage.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()

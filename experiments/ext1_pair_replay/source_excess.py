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
    # Two witnesses per sampled pair, one from a different source of this class.
    others=[np.where((y==y[a[0]])&(index!=i))[0] for i,a in enumerate(pool)]
    x=np.zeros((2,2,len(y),2,4,3),np.float32)
    for h,seed in enumerate([142,143]):
        gen=np.random.default_rng(seed);ctrl=np.random.default_rng(seed+10000);k=2048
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
                    if b==0:continue
                    alt=ctrl.choice(others[j],size=k)
                    assert (y[alt]==c).all() and (index[alt]!=j).all()
                    def miss(v):
                        wrong=r[:,v,a]>r[:,v,u]
                        return np.vstack((wrong,wrong.all(0)))
                    S,C=miss(other),miss(alt)
                    bins=np.stack([S&C,S&~C,C&~S],axis=1)
                    valid=photo[j,a]<photo[j,u]
                    for k0,mask in enumerate([valid,valid&(a!=src[i].item())]):
                        x[h,b-1,i,k0]=(bins&mask).mean(-1)*loss
            if i%4000==0:print(h,i,flush=True)
    print(x.mean(2)[:,:,:,3,:])
    np.savez_compressed(io.OUT/'source_excess.npz',x=x,cache=log['sha256'],code=io.sha(__file__),bl=io.sha(bl.__file__),ref=io.sha(io.OUT/'reloss.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()

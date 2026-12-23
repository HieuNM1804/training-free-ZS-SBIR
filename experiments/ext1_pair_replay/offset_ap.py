"""Ext-1 conditional AP accounting from frozen scores. No retrieval output."""
import cupy as cp
import torch
import numpy as np
from .head_pairs import io,freeze
from experiments.ext1_visual_error_audit.audit import order

CODE=r'''
extern "C" __global__ void delta(const float *s,const short *r,const int *cls,
 const int *pos,const double *m,const double *v,int P,int G,int y,int *out){
 int t=threadIdx.x,i=blockIdx.x/P,p=pos[blockIdx.x%P];
 int k[21]={0};
 for(int n=t;n<G;n+=128){
  int b=cls[n]; if(b==y)continue;
  bool old=r[i*G+p]>r[i*G+n]; double d=(double)s[i*G+p]-s[i*G+n];
  double a=m[b*G+p]-m[b*G+n], h=v[b*G+p]-v[b*G+n];
  double w[]={a,h,a-h,-a,-h,h-a};
  k[0]+=old; k[1]+=old!=(d<0); k[2]+=old && d>a && d>h;
  #pragma unroll
  for(int j=0;j<6;j++){
    k[3+j]+=old && d>w[j];
    k[9+j]+=!old && d<w[j];
    k[15+j]+=d==w[j];
  }
 }
 #pragma unroll
 for(int j=0;j<21;j++){
  for(int step=16;step;step>>=1)k[j]+=__shfl_down_sync(0xffffffff,k[j],step);
  if(!(t%32))atomicAdd(out+blockIdx.x*21+j,k[j]);
 }
}'''


def check(s,r,c,p,m,v,y,out):
    n=torch.where(c!=y)[0]
    dm,dh=[f[c[n],p]-f[c[n],n] for f in (m,v)]
    w=torch.stack([dm,dh,dm-dh,-dm,-dh,dh-dm])
    d=s[0,p].double()-s[0,n].double()
    old=r[0,p]>r[0,n]
    expected=torch.cat([torch.stack([old.sum(),(old!=(d<0)).sum(),(old&(d>dm)&(d>dh)).sum()]),
                        (old&(d>w)).sum(1),(~old&(d<w)).sum(1),(d==w).sum(1)])
    assert torch.equal(expected,out[0,0].long())


@torch.inference_mode()
def run():
    io.setup()
    q,meta=freeze.source('sketch');g,_=freeze.source('photo')
    q,g=q['visual'].cuda(),g['visual'].cuda()
    scores=torch.cat([t@g.T for t in q.split(64)])
    ranks=torch.cat([order(t) for t in scores.split(64)]).cuda()
    _,gl,src=io.labels();c=gl.cuda().int(); y=c[src]
    ids,j=src.unique(return_inverse=True)
    w=j.bincount()[j].cuda().double()
    assert (gl[ids].bincount()==100).all()
    means=torch.stack([torch.stack([(q[y==i].double()/w[y==i,None]).sum(0)/100 for i in range(25)]),
                       torch.stack([g[ids[gl[ids]==i]].double().mean(0) for i in range(25)])])
    kernel=cp.RawKernel(CODE,'delta')
    stats=torch.zeros(len(q),2,29,dtype=torch.double,device='cuda')
    for a in range(25):
        pos=torch.where(c==a)[0].int();P=len(pos)
        for b in range(2):
            mean=(means.sum(1,keepdim=True)-means[:,a:a+1]-(1-b)*means)/(23+b)
            m,v=(mean@g.double().T).contiguous().unbind()
            for ix in torch.where(y==a)[0].split(96):
                s=scores[ix];r=ranks[ix];N=len(ix)
                out=torch.zeros(N,P,21,dtype=torch.int,device='cuda')
                args=tuple(cp.from_dlpack(z) for z in (s,r,c,pos,m,v))
                with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
                    kernel((N*P,),(128,),(*args,np.int32(P),np.int32(len(g)),np.int32(a),cp.from_dlpack(out)))
                check(s,r,c,pos[0],m,v,a,out)
                rank=r[:,pos].double(); k=rank-out[:,:,0]
                assert torch.equal(k.sort(1).values,torch.arange(1,P+1,device='cuda').expand_as(k))
                fixed=out[:,:,3:9]; new=out[:,:,9:15]
                gain=k[:,:,None]/(rank[:,:,None]-fixed)-k[:,:,None]/rank[:,:,None]
                net=k[:,:,None]/(rank[:,:,None]-fixed+new)-k[:,:,None]/rank[:,:,None]
                stats[ix,b]=torch.cat([out[:,:,:9]/rank[:,:,None],gain,net,out[:,:,15:]/rank[:,:,None],new[:,:,:2]/rank[:,:,None]],2).mean(1)
        if a%5==0:print(a,stats[y==a].mean(0)[:,15:18].tolist(),flush=True)
    print(stats.mean(0).tolist(),flush=True)
    np.savez_compressed(io.OUT/'offset_ap.npz',x=stats.cpu().numpy(),code=io.sha(__file__),inputs=list(meta['tensors'].values()),gpu=torch.cuda.get_device_name())

if __name__=='__main__':run()

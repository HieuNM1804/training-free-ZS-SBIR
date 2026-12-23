"""Full-gallery pair dominance for four cones of patch weights, Ext-1 only."""
import torch,numpy as np,cupy as cp
from torch.nn.functional import normalize
from .head_pairs import io,freeze
kernel=cp.RawKernel(r'''
extern "C" __global__ void count(const double *s,const int *ix,const int *y,const int *lab,const int *L,int *out){
 int h=blockIdx.x, r=h%800,t=h/800,b=t/4,p=ix[y[b]*800+r];if(p<0)return;
 const double *a=s+(long long)t*50*17100;int n=(t%2)?L[b]+1:50;
 int z=0;for(int j=threadIdx.x;j<17100;j+=128){
   if(lab[j]==y[b])continue;
   int i=0;while(i<n && a[i*17100+j]-a[i*17100+p]>1.e-5)++i;
   z+=(i==n);
 }
 for(int k=16;k;k>>=1)z+=__shfl_down_sync(0xffffffff,z,k);
 if(!(threadIdx.x%32))atomicAdd(out+h,z);
}''','count')
@torch.inference_mode()
def run():
 io.setup();v,o,op,log=freeze.cached('sketch');g=freeze.source('photo')[0]['visual'].cuda().double();_,gl,src=io.labels();Y=gl[src];rows=[];err=0.
 idx=torch.full((25,800),-1,dtype=torch.int32,device='cuda');lab=gl.int().cuda()
 for i in range(25):
    w=torch.where(gl==i)[0];idx[i,:len(w)]=w.cuda()
 with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
    for j in range(0,len(v),32):
        sl=slice(j,j+32);a=o['attention'][sl].cuda();e=o['edge'][sl].cuda()>0
        B=len(a);y=Y[sl].int().cuda();n=e.sum(1).int();assert n.min()>0
        m=freeze.linear((v[sl].cuda()*a[...,None]).transpose(1,2).flatten(2),op).double()
        err=max(err,(normalize(m.sum(1))-o['visual'][sl].cuda()).abs().max().item())
        def sort(x):
            order=x.argsort(dim=1,descending=True,stable=True)
            return m.gather(1,order[:,:,None].expand_as(m))
        mass=a.mean(1);assert mass.min()>0
        whole=m.sum(1);ink=(m*e[:,:,None]).sum(1)
        m=m/mass[...,None].double();attention_order=mass;random=torch.rand_like(mass)
        u=sort(random);w=sort(random.masked_fill(~e,-2))
        ru=sort(attention_order);rw=sort(attention_order.masked_fill(~e,-2))
        rays=normalize(torch.stack([u.cumsum(1),w.cumsum(1),ru.cumsum(1),rw.cumsum(1)],1),dim=3)
        common=normalize(torch.stack([whole,ink,whole,ink],1),dim=2)
        rays=torch.cat([common[:,:,None,:],rays],2)
        s=(rays.flatten(0,2)@g.T).reshape(B,4,50,17100).contiguous()
        out=torch.zeros((B,4,800),dtype=torch.int32,device='cuda')
        kernel((B*4*800,),(128,),tuple(cp.asarray(t) for t in (s,idx,y,lab,n,out)))
        if j%2048==0:
            target=(lab==y[0]);positive=target.nonzero().flatten();bad=(~target).nonzero().flatten()
            for k in range(4):
                vals=s[0,k,:(int(n[0])+1 if k%2 else 50)]
                ref=torch.cat([((vals[:,None,bad]-vals[:,ix,None])>1e-5).all(0).sum(1) for ix in positive.split(32)])
                assert (out[0,k,:len(positive)]==ref).all()
            print(j,err,out[0].sum(1).tolist(),flush=True)
        rows.append(out.cpu());del s
 assert err<2e-6
 counts=torch.cat(rows).numpy()
 labels=Y.numpy();sizes=np.bincount(gl.numpy())[labels];rank=np.arange(1,801)
 loss=np.zeros((len(labels),4));num=np.zeros_like(loss)
 for key in np.unique(sizes):
    hit=sizes==key;z=np.sort(counts[hit,:,:key],axis=-1)
    assert (z>=0).all()
    loss[hit]=(z/(z+rank[:key])).mean(2);num[hit]=z.sum(2)
 print('lower bounds',loss.mean(0)*100,'pairs',num.sum(0),flush=True)
 np.savez_compressed(io.OUT/'common_ray.npz',x=loss,num=num,y=labels,err=err,code=io.sha(__file__),cache=log['sha256'],gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
"""Ext-1 diagnostic. Split the loss calculation, keeping the full score table."""
from .one_direction import io,freeze,torch,np,normalize,ranks,cp
count=cp.RawKernel(r'''
extern "C" __global__ void tally(int* ids,int* lab,int* r,int* a,int* fold,int* out){
 int h=blockIdx.x,t=threadIdx.x,b=h/800,i=ids[h],N=17100;if(i<0)return;
 r+=b*N;a+=b*N;fold+=lab[i]*N;
 int c[5]={}; int f=fold[i],s=r[i],u=a[i];
 for(int j=t;j<N;j+=128)if(fold[j]==f){
   int neg=lab[i]!=lab[j],x=r[j]<s,y=a[j]<u;
   c[0]+=x;c[1]+=y;c[2]+=x&neg;c[3]+=y&neg;c[4]+=x&y&neg;
 }
 for(int k=0;k<5;k++){
  int v=c[k];for(int z=16;z;z>>=1)v+=__shfl_down_sync(0xffffffff,v,z);
  if(!(t%32))atomicAdd(out+h*5+k,v);
 }
}''','tally')
def stat(ids,lab,r,a,fold,check):
 c=torch.zeros((*ids.shape,5),device='cuda',dtype=torch.int32)
 with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
    count((ids.numel(),),(128,),tuple(cp.asarray(t) for t in (ids,lab,r,a,fold,c)))
 group=fold[lab[ids[:,0]].long().unsqueeze(1),ids.long().clamp_min(0)]
 x,y,p,q,m=c.double().unbind(2)
 v=torch.stack([(p-m)/(x+1),(q-m)/(y+1),1-q/(y+1),1-p/(x+1)],2)
 results=[]
 for f in (0,1):
    mask=(ids>=0)&(group==f)
    out=(v*mask[:,:,None]).sum(1)/mask.sum(1)[:,None]
    if check:
        positives=ids[0,mask[0]].long();label=lab[positives[0]]
        negatives=(lab!=label)&(fold[label]==f)
        def inv(rank):return rank[0,positives,None]>rank[0,negatives][None,:]
        u0,u1=inv(r),inv(a)
        def weigh(rank,wrong):
            rr=(rank[0,positives,None]>=rank[0,fold[label]==f][None,:]).sum(1)
            return (wrong.sum(1).double()/rr).mean()
        torch.testing.assert_close(out[0],torch.stack([weigh(r,u0&~u1),weigh(a,u1&~u0),1-weigh(a,u1),1-weigh(r,u0)]))
    results.append(out)
 return torch.stack(results,1)

@torch.inference_mode()
def run():
 io.setup();v,o,op,meta=freeze.cached('sketch');P=freeze.source('photo')[0]['visual'].cuda().double()
 _,gl,src=io.labels();Y=gl[src];lab=gl.int().cuda();rows=[];N=len(P)
 ix=torch.full((25,800),-1,dtype=torch.int32,device='cuda');rng=np.random.default_rng(42)
 folds=np.zeros((25,N),dtype=np.int32);L=gl.numpy()
 for k in range(25):
    z=np.where(L==k)[0];ix[k,:len(z)]=torch.from_numpy(z).cuda()
    other=rng.permutation(np.delete(np.arange(25),k))
    folds[k,np.isin(L,other[:12])]=1
    folds[k,rng.permutation(z)[:len(z)//2]]=1
 fold=torch.from_numpy(folds).cuda()
 for l in range(0,len(v),64):
    sl=slice(l,l+64);a=o['attention'][sl].cuda();B=len(a);y=Y[sl].cuda()
    m=freeze.linear((v[sl].cuda()*a[...,None]).transpose(1,2).flatten(2),op).double()
    F=o['visual'][sl].cuda()@P.float().T;r=ranks(F);ids=ix[y]
    dirs=normalize(m,dim=2);loss=[]
    for k in range(0,49,7):
        sims=(dirs[:,k:k+7]@P.T).reshape(B*7,-1)
        rank=(sims.argsort(dim=1,descending=True,stable=True).argsort(1)+1).int().contiguous()
        rep=lambda t:t.repeat_interleave(7,dim=0)
        c=stat(rep(ids),lab,rep(r),rank,fold,l%2048==0 and k==0).reshape(B,7,2,4)
        loss.append(c)
    rows.append(torch.cat(loss,1).cpu())
    if l%2048==0:print(l,flush=True)
 x=torch.cat(rows).numpy();assert np.isfinite(x).all() and x.min()>=0 and x.max()<=1
 np.savez_compressed(io.OUT/'risk_split.npz',x=x,fold=folds,code=io.sha(__file__),cache=meta['sha256'],gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()

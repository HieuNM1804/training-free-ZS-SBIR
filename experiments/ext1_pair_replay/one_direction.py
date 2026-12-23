"""Labelled diagnostic. Hold one direction fixed over the original gallery."""
from .tied_exact import io,freeze,torch,np,cp,nnls,normalize,ranks,score
kernel=cp.RawKernel(r'''
extern "C" __global__ void common(const int *a,const int *b,const int *lab,const int *ids,int *out){
 int h=blockIdx.x,i=ids[h],r=h/800,t=threadIdx.x;if(i<0)return;
 a+=r*17100;b+=r*17100;int n=0;
 for(int j=t;j<17100;j+=128)n+=(lab[j]!=lab[i]&&a[j]<a[i]&&b[j]<b[i]);
 for(int k=16;k;k>>=1)n+=__shfl_down_sync(0xffffffff,n,k);
 if(!(t%32))atomicAdd(out+h,n);
}''','common')

def audit(base,after,lab,ids,choice,positive):
    shared=torch.zeros_like(ids);B=len(base)
    with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        kernel((B*800,),(128,),tuple(cp.asarray(x) for x in (base,after,lab,ids,shared)))
    valid=ids>=0;P=valid.sum(1);w=valid/P.double()[:,None];k=torch.arange(1,801,device='cuda');row=torch.arange(B,device='cuda')
    def parts(r):
        rr=r.gather(1,ids.long().clamp_min(0));ord=rr.masked_fill(~valid,20000).argsort(1).argsort(1)+1
        cnt=rr-ord;assert (cnt[valid]>=shared[valid]).all()
        return (w*(cnt-shared)/rr).sum(1),(w*shared/rr).sum(1),rr
    fixed,c0,_=parts(base);new,c1,rr=parts(after)
    donor=after[row,choice][:,None]
    forced=torch.where(rr==donor,17100,rr-(rr>donor).int()) if positive else rr+(rr<donor).int()
    worst=(w*k/forced.masked_fill(~valid,20000).sort(1).values).sum(1)
    return torch.stack([fixed,new,c0,c1,worst],1)

def direction(R,p):
    A=R.T.copy();w,_=nnls(A,p,maxiter=1000)
    if not w.any():w[(A.T@p).argmax()]=1.
    u=A@w;return u/np.linalg.norm(u)

@torch.inference_mode()
def run():
    io.setup();v,o,op,meta=freeze.cached('sketch');P=freeze.source('photo')[0]['visual'].cuda().double()
    _,gl,src=io.labels();Y=gl[src];lab=gl.int().cuda();rng=np.random.default_rng(42)
    ix=torch.full((25,800),-1,device='cuda',dtype=torch.int32)
    donor=np.zeros((len(P),2),np.int64);rows=[];err=0.
    for k in range(25):
        ids=np.flatnonzero(gl.numpy()==k);ix[k,:len(ids)]=torch.tensor(ids,device='cuda')
        donor[ids,0]=ids[(np.arange(len(ids))+rng.integers(1,len(ids),len(ids)))%len(ids)]
        donor[ids,1]=rng.choice(np.flatnonzero(gl.numpy()!=k),len(ids))
    chosen=torch.from_numpy(donor)[src]
    for l in range(0,len(v),64):
        sl=slice(l,l+64);a=o['attention'][sl].cuda();b=a.mean(1)
        m=freeze.linear((v[sl].cuda()*a[...,None]).transpose(1,2).flatten(2),op).double()
        idx=b.argsort(dim=1,descending=True,stable=True)
        R=normalize((m/b.double()[...,None]).gather(1,idx[:,:,None].expand_as(m)).cumsum(1),dim=-1).cpu().numpy()
        y=Y[sl];ids=ix[y.cuda()];F=o['visual'][sl].cuda()@P.float().T
        base=ranks(F);f=score.evaluate.batched_metrics(F.cpu(),y,gl,0,100)[:,0];batch=[]
        for k in range(2):
            h=chosen[sl,k].cuda();t=P[h].cpu().numpy()
            q=np.stack([direction(A,r) for A,r in zip(R,t)])
            z=(torch.from_numpy(q).cuda()@P.T).float();ap=score.evaluate.batched_metrics(z.cpu(),y,gl,0,100)[:,0]
            x=audit(base,ranks(z),lab,ids,h,k==0).cpu()
            err=max(err,(x[:,0]+x[:,2]+f-1).abs().max().item(),(x[:,1]+x[:,3]+ap-1).abs().max().item())
            assert err<1e-6 and (x[:,4]<=ap+1e-6).all()
            batch.append(torch.column_stack((x,f,ap)))
        rows.append(torch.stack(batch,1))
        if l%2048==0:print('batch',l,err,flush=True)
    x=torch.cat(rows).numpy();print('means',x.mean(0),flush=True)
    np.savez_compressed(io.OUT/'one_direction.npz',x=x,chosen=chosen.numpy(),code=io.sha(__file__),cache=meta['sha256'],gpu=torch.cuda.get_device_name(),evaluator=io.sha(score.evaluate.__file__),err=err)
if __name__=='__main__':run()

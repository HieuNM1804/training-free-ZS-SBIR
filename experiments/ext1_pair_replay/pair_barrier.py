"""Partition fixed-reader loss with per-pair sign tests. Ext-1 diagnostic only."""
from .tied_exact import solver,io,freeze,torch,np,cp,nnls,normalize,ranks,score
kernel=cp.RawKernel(r'''
extern "C" __global__ void parts(const int* ids,const int* lab,const int* rank,const double* s,const double* x,const int* e,int* out){
 int h=blockIdx.x,b=h/800,i=ids[h],t=threadIdx.x;if(i<0)return;
 const int N=17100;rank+=b*N;s+=b*49*N;x+=b*49*N;e+=b*49;
 int a[5]={0};
 for(int j=t;j<N;j+=128){
  if(lab[i]==lab[j]||rank[j]>rank[i])continue;
  double u=-3.,v=-3.,w=-3.;
  for(int k=0;k<49&&u<=1.e-5;k++)u=fmax(u,s[k*N+i]-s[k*N+j]);
  if(u<=0.)for(int k=0;k<49;k++){
   double q=x[k*N+i]-x[k*N+j];v=fmax(v,q);if(e[k])w=fmax(w,q);
  }
  a[u>0.?0:(v>0.?(w>0.?1:2):3)]++;
  a[4]+=fabs(u)<=1.e-5||fabs(v)<=1.e-5;
 }
 for(int c=0;c<5;c++){
  int z=a[c];for(int k=16;k;k>>=1)z+=__shfl_down_sync(0xffffffff,z,k);
  if(!(t%32))atomicAdd(out+h*5+c,z);
 }
}''','parts')

def verify_part(s,x,e,lab,r,id,c):
    for k in (0,25,100):
        i=id[k];j=(lab!=lab[i])&(r<r[i]);u=(s[:,i,None]-s[:,j]).amax(0)
        z=x[:,i,None]-x[:,j];v=z.amax(0);w=z[e.bool()].amax(0)
        masks=[u>0,(u<=0)&(w>0),(u<=0)&(v>0)&(w<=0),(u<=0)&(v<=0),(u.abs()<=1e-5)|((u<=0)&(v.abs()<=1e-5))]
        assert torch.equal(torch.stack([q.sum() for q in masks]),c[k].long())
@torch.inference_mode()
def run():
    io.setup();v,o,op,meta=freeze.cached('sketch');P=freeze.source('photo')[0]['visual'].cuda().double()
    _,gl,src=io.labels();Y=gl[src];lab=gl.int().cuda();rng=np.random.default_rng(42)
    ix=torch.full((25,800),-1,device='cuda',dtype=torch.int32)
    for k in range(25):
        z=torch.where(gl==k)[0];ix[k,:len(z)]=z.cuda()
    fallback=0;rows=[];err=0.
    for l in range(0,len(v),64):
        sl=slice(l,l+64);a=o['attention'][sl].cuda();b=a.mean(1);B=len(a);N=len(P)
        m=freeze.linear((v[sl].cuda()*a[...,None]).transpose(1,2).flatten(2),op).double()
        idx=b.argsort(dim=1,descending=True,stable=True)
        R=normalize((m/b.double()[...,None]).gather(1,idx[:,:,None].expand_as(m)).cumsum(1),dim=-1)
        G=(R@R.mT).contiguous();S=(R.flatten(0,1)@P.T).view(B,49,N).contiguous()
        out=S.new_empty(B,N);coef=S.new_zeros(B,N,49)
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            solver(((N+127)//128,B),(128,),tuple(cp.asarray(x) for x in (G,S,out,coef))+(np.int32(N),))
        for i,j in (out==-2).nonzero().tolist():
            fallback+=1;A=R[i].cpu().numpy().T.copy();t=P[j].cpu().numpy();w,_=nnls(A,t,maxiter=1000)
            if not w.any():w[(A.T@t).argmax()]=1.
            coef[i,j]=torch.from_numpy(w/np.linalg.norm(A@w)).cuda();out[i,j]=coef[i,j]@S[i,:,j]
        err=max(err,(out-(coef*S.mT).sum(2)).abs().max().item(),((coef@G*coef).sum(2)-1).abs().max().item())
        assert err<1e-7 and coef.min()>=0
        y=Y[sl];F=o['visual'][sl].cuda()@P.float().T;M=out.float();hit=lab[None]==y.cuda()[:,None]
        rf=ranks(F);rm=ranks(M);z=torch.arange(B,device='cuda');i=src[sl].cuda();gain=M-F
        jf=rf.masked_fill(hit,20000).argmin(1);jm=rm.masked_fill(hit,20000).argmin(1)
        ids=ix[y.cuda()];valid=ids>=0;Pcnt=valid.sum(1);e=(o['edge'][sl].cuda()>0).int().contiguous()
        X=normalize(m,dim=2);T=(X.flatten(0,1)@P.T).view(B,49,N).contiguous()
        c=torch.zeros(B,800,5,device='cuda',dtype=torch.int32)
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            kernel((B*800,),(128,),tuple(cp.asarray(t) for t in (ids,lab,rf,S,T,e,c)))
        if l%2048==0:
            verify_part(S[0],T[0],e[0],lab,rf[0],ids[0],c[0]);print(l,err,fallback,flush=True)
        rr=rf.gather(1,ids.long().clamp_min(0));cost=(c.double()/rr[...,None]).sum(1)/Pcnt[:,None]
        f=score.evaluate.batched_metrics(F.cpu(),y,gl,0,100)[:,0].cuda();assert (cost[:,:4].sum(1)+f-1).abs().max()<1e-6
        j=torch.where(rf[z,i]>rf[z,jf],jf,jm);D=T[z,:,i]-T[z,:,j];C=S[z,:,i]-S[z,:,j]
        vals=[jf,jm,rf[z,i],rf[z,jf],rm[z,i],rm[z,jm],rm[z,jf],C.amax(1),D.amax(1),D.masked_fill(~e.bool(),-10).amax(1),D.argmax(1),C.argmax(1),M[z,i],M[z,jm],f]
        rows.append(torch.column_stack([cost,c.sum(1).double()]+[t.double() for t in vals]).cpu())
    np.savez_compressed(io.OUT/'pair_barrier.npz',x=torch.cat(rows).numpy(),err=err,code=io.sha(__file__),cache=meta['sha256'],gpu=torch.cuda.get_device_name(),evaluator=io.sha(score.evaluate.__file__))
if __name__=='__main__':run()

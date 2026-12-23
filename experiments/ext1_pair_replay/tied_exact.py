"""Ordered patch cones. Each sketch and photo is encoded independently. Only the scorer compares them."""
import numpy as np,torch,cupy as cp
from torch.nn.functional import normalize
from scipy.optimize import nnls
from .head_pairs import io,freeze
from experiments.ext1_visual_error_audit.mvp import score

# Active-set NNLS on a Gram matrix. Numerical fallback is exact CPU NNLS.
solver=cp.RawKernel(r'''
#define D 10
extern "C" __global__ void project(const double *G,const double *S,double *dest,double *coef,int N){
    int b=blockIdx.y,p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=N)return;
    const double *g=G+2401*b,*s=S+(b*49)*N+p;
    double *out=dest+b*N+p;double *wgt=coef+(b*N+p)*49;
    int a[D],d=0,steps=0;
    double x[D],T[D*D],z[D];
    *out=-2.;
    for(int it=0;it<40;++it){
        double best=-1.e20;int idx=0;
        for(int i=0;i<49;++i){
            double w=s[i*N];
            for(int j=0;j<d;++j)w-=x[j]*g[a[j]*49+i];
            if(w>best){idx=i;best=w;}
        }
        if(d==0 && best<=0.){*out=best;wgt[idx]=1.;return;}
        if(d>0 && best<=1.e-11){
            double v=0.;for(int j=0;j<d;++j)v+=s[a[j]*N]*x[j];
            if(v>0.){*out=sqrt(v); for(int j=0;j<d;++j)wgt[a[j]]=x[j]/(*out);}
            return;
        }
        if(d>=D)return;
        a[d]=idx;x[d++]=0.;
        while(++steps<=64){
            for(int i=0;i<d;++i){
                double r=s[a[i]*N];
                for(int j=0;j<=i;++j){
                    double v=g[a[i]*49+a[j]];
                    for(int k=0;k<j;++k)v-=T[i*D+k]*T[j*D+k];
                    if(i==j){if(v<1.e-13)return;T[i*D+j]=sqrt(v);}
                    else{v/=T[j*D+j];T[i*D+j]=v;r-=v*z[j];}
                }
                z[i]=r/T[i*D+i];
            }
            int remove=-1;double alpha=1.;
            for(int i=d-1;i>=0;--i){
                double r=z[i];for(int j=i+1;j<d;++j)r-=T[j*D+i]*z[j];
                z[i]=r/T[i*D+i];
                if(z[i]<=0.){
                    double t=x[i]>0.?x[i]/(x[i]-z[i]):0.;
                    if(t<=alpha){alpha=t;remove=i;}
                }
            }
            if(remove<0){for(int i=0;i<d;++i)x[i]=z[i];break;}
            for(int i=0;i<d;++i)x[i]+=alpha*(z[i]-x[i]);
            --d;
            for(int i=remove;i<d;++i){x[i]=x[i+1];a[i]=a[i+1];}
            if(d==0)return;
        }
        if(steps>64)return;
    }
}''','project')


# One block per positive. Binary indicators record F correct, own, same-class and other-class rescue.
count=cp.RawKernel(r'''
extern "C" __global__ void partition(const double *S,const double *coef,const int *rank,
 const int *base,const int *y,const int *lab,const int *ix,const int *same,const int *other,int *out){
 int b=blockIdx.x/800,i=ix[800*y[b]+blockIdx.x%800],t=threadIdx.x;
 if(i<0)return;
 const int N=17100;int n=rank[b*N+i],f=base[b*N+i];const double *a=S+b*49*N;
 __shared__ double w[3][49],p[3];
 if(t<3){
    int h=t==0?i:(t==1?same[i]:other[i]);double v=0.;
    for(int k=0;k<49;++k){double c=coef[(b*N+h)*49+k];w[t][k]=c;v+=c*a[k*N+i];}
    p[t]=v;
 }
 __syncthreads();
 int acc[16]={0};
 for(int j=t;j<N;j+=128){
    if(lab[j]==y[b]||rank[b*N+j]>n)continue;
    int bits=base[b*N+j]>f?8:0;double u=0.,v=0.,z=0.;
    for(int k=0;k<49;++k){
       if(w[0][k]+w[1][k]+w[2][k]==0.)continue;
       double q=a[k*N+j]; u+=q*w[0][k];v+=q*w[1][k];z+=q*w[2][k];
    }
    bits+=(p[0]-u>1.e-5)*4+(p[1]-v>1.e-5)*2+(p[2]-z>1.e-5);acc[bits]++;
 }
 for(int c=0;c<16;++c){
   int v=acc[c];for(int k=16;k;k>>=1)v+=__shfl_down_sync(0xffffffff,v,k);
   if(!(t%32))atomicAdd(out+blockIdx.x*16+c,v);
 }
}''','partition')

def ranks(scores):
    order=((scores.float().cpu()+1.)*.5).clamp(min=torch.finfo(torch.float32).eps,max=1.).topk(17100,1,sorted=True).indices
    rank=torch.empty_like(order,dtype=torch.int32)
    return rank.scatter_(1,order,torch.arange(1,17101,dtype=torch.int32).expand_as(rank)).cuda()
@torch.inference_mode()
def run():
    io.setup();v,o,op,meta=freeze.cached('sketch');P=freeze.source('photo')[0]['visual'].cuda().double()
    _,gl,src=io.labels();Y=gl[src];lab=gl.int().cuda();rows=[];err=0.;fallback=0;actual=[];baseline=[]
    ix=torch.full((25,800),-1,device='cuda',dtype=torch.int32);rng=np.random.default_rng(42)
    same=np.empty(len(P),np.int32);other=same.copy()
    for k in range(25):
        ids=np.flatnonzero(gl.numpy()==k);ix[k,:len(ids)]=torch.tensor(ids,device='cuda')
        cycle=rng.permutation(ids);same[cycle]=np.roll(cycle,1)
        other[ids]=rng.choice(np.flatnonzero(gl.numpy()!=k),len(ids))
    assert (same!=np.arange(len(P))).all() and (gl[same]==gl).all() and (gl[other]!=gl).all()
    same,other=[torch.from_numpy(x).cuda() for x in (same,other)]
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
        rank=ranks(out);base=ranks(o['visual'][sl].cuda()@P.float().T)
        y=Y[sl].int().cuda();nums=torch.zeros((B,800,16),device='cuda',dtype=torch.int32)
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            count((B*800,),(128,),tuple(cp.asarray(z) for z in (S,coef,rank,base,y,lab,ix,same,other,nums)))
        good=ix[y.long()];mask=good>=0;den=mask.sum(1)
        rr=rank.gather(1,good.long().clamp_min(0)).double()
        cost=(nums.double()/rr[:,:,None]).sum(1)/den[:,None]
        hit=lab[None]==y[:,None]
        ap=score.evaluate.batched_metrics(out.float().cpu(),Y[sl],gl,0,100)[:,0]
        assert (cost.sum(1).cpu()+ap-1).abs().max()<1e-6
        rows.append(cost.cpu());actual.append(ap);baseline.append(score.evaluate.batched_metrics((o['visual'][sl].cuda()@P.float().T).cpu(),Y[sl],gl,0,100)[:,0])
        if l%2048==0:print('batch',l,'err',err,'fallback',fallback,flush=True)
    arr=torch.cat(rows).numpy()
    print('cost',arr.mean(0),flush=True)
    np.savez_compressed(io.OUT/'tied_exact.npz',x=arr,ap=torch.cat(actual).numpy(),base=torch.cat(baseline).numpy(),y=Y.numpy(),err=err,fallback=fallback,code=io.sha(__file__),cache=meta['sha256'],gpu=torch.cuda.get_device_name(),evaluator=io.sha(score.evaluate.__file__))
if __name__=='__main__':run()

"""Ordered patch cones. Each sketch and photo is encoded independently. Only the scorer compares them."""
import numpy as np,torch,cupy as cp
from torch.nn.functional import normalize
from scipy.optimize import nnls
from .head_pairs import io,freeze
from experiments.ext1_visual_error_audit.mvp import score

# Active-set NNLS on a Gram matrix. Numerical fallback is exact CPU NNLS.
solver=cp.RawKernel(r'''
#define D 10
extern "C" __global__ void project(const double *G,const double *S,double *dest,int N){
    int b=blockIdx.y,p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=N)return;
    const double *g=G+2401*b,*s=S+(b*49)*N+p;
    double *out=dest+b*N+p;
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
        if(d==0 && best<=0.){*out=best;return;}
        if(d>0 && best<=1.e-11){
            double v=0.;for(int j=0;j<d;++j)v+=s[a[j]*N]*x[j];
            if(v>0.)*out=sqrt(v);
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

def project(R,P):
    B=R.size(0);N=P.size(0);G=(R@R.mT).contiguous();S=(R.flatten(0,1)@P.T).view(B,49,N).contiguous()
    out=S.new_empty((B,N))
    with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        solver(((N+127)//128,B),(128,),tuple(cp.asarray(t) for t in (G,S,out))+(np.int32(N),))
    def exact(i,j):
        A=R[i].cpu().numpy().T.copy();q=P[j].cpu().numpy()
        w,_=nnls(A,q,maxiter=1000);v=A@w
        return np.linalg.norm(v) if w.any() else (A.T@q).max()
    missed=(out==-2).nonzero().tolist()
    for i,j in missed:out[i,j]=exact(i,j)
    test=max(abs(out[i,j].item()-exact(i,j)) for i,j in ((0,0),(B-1,N-1),(B//2,N//3)))
    best=S.amax(1)
    assert test<1.e-7 and (out>=best-1e-7).all() and out.max()<1.000001
    return out,best,test,len(missed)

@torch.inference_mode()
def run():
    io.setup();v,o,op,log=freeze.cached('sketch');P=freeze.source('photo')[0]['visual'].cuda().double()
    _,gl,src=io.labels();y=gl[src];rows=[];gains=[];err=0.;test=0.;fallback=0
    for l in range(0,len(v),64):
        sl=slice(l,l+64);a=o['attention'][sl].cuda();b=a.mean(1);assert b.min()>0
        m=freeze.linear((v[sl].cuda()*a[...,None]).transpose(1,2).flatten(2),op).double()
        base=normalize(m.sum(1));err=max(err,(base-o['visual'][sl].cuda()).abs().max().item())
        order=b.argsort(dim=1,descending=True,stable=True)
        def rays(table):
            v1=table.gather(1,order[:,:,None].expand_as(table))
            return normalize(v1.cumsum(1),dim=-1)
        new,top,err1,miss1=project(rays(m/b.double()[...,None]),P)
        old,_,err2,miss2=project(rays(m),P)
        test=max(test,err1,err2);fallback+=miss1+miss2
        ref=base@P.T
        assert min((new-ref).min().item(),(old-ref).min().item())>=-1.e-6
        hit=y[sl,None].cuda()==gl[None].cuda();out=[];part=[]
        for t in (new,old,top):
            out.append(score.evaluate.batched_metrics(t.float().cpu(),y[sl],gl,0,100))
            part.append(torch.stack([((t-ref)*mask).sum(1)/mask.sum(1) for mask in (hit,~hit)],1).cpu())
        rows.append(torch.stack(out,1));gains.append(torch.stack(part,1))
        if l%2048==0:print('processed',l,'vector',err,'solver',test,'cpu',fallback,flush=True)
    assert err<2e-6
    ap=torch.cat(rows).numpy();print('metrics',ap.mean(0,dtype=float)*100,flush=True)
    np.savez_compressed(io.OUT/'ordinal_projection.npz',ap=ap,y=y.numpy(),shift=torch.cat(gains).numpy(),err=err,test=test,fallback=fallback,code=io.sha(__file__),cache=log['sha256'],weights=io.visual.CHECKPOINT_SHA,gpu=torch.cuda.get_device_name(),evaluator=io.sha(score.evaluate.__file__))
if __name__=='__main__':run()

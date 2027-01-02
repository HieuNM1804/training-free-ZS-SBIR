"""Exact two-sided, two-name question. CUDA evaluates all 32*32 proposals per pair."""
from direct_core import t
import cupy as cp

K=32
CODE=r"""
extern "C" __global__ void compare(const double* q, const double* p, const long long* qi, const long long* pi,
    const double* a, const double* b, const int n, const int m, const int dim, double* res){
    int pos=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    int k=threadIdx.x%32;
    if(pos>=n*m)return;
    int x=pos/m, y=pos%m;
    int u=(int)qi[32*x+k], v=(int)pi[32*y+k];
    // The two distributions are looked up only for this one query and this one photo.
    double qu=q[x*dim+u], qv=q[x*dim+v], pu=p[y*dim+u], pv=p[y*dim+v];
    double au=a[32*x+k], bv=b[32*y+k];
    double pvrev=__shfl_sync(0xffffffff,pv,31-k);
    double D=0., C=0., sign=0., uniform=0., rev=0.;
    #pragma unroll 4
    for(int i=0;i<32;++i){
        int word=__shfl_sync(0xffffffff,u,i);
        double l=__shfl_sync(0xffffffff,qu,i);
        double r=__shfl_sync(0xffffffff,pu,i);
        double w=__shfl_sync(0xffffffff,au,i)*bv;
        double qdif=(l-qv)/(l+qv), pdif=(r-pv)/(r+pv);
        double f=qdif*pdif;
        bool same=(word==v);
        D+=same?w:0.;
        C+=w*f;
        sign+=w*(same?1.:(double)((f>0)-(f<0)));
        uniform+=same?1.:f;
        rev+=same?0.:w*qdif*((r-pvrev)/(r+pvrev));
    }
    for(int offset=16;offset>0;offset/=2){
        D+=__shfl_down_sync(0xffffffff,D,offset);
        C+=__shfl_down_sync(0xffffffff,C,offset);
        sign+=__shfl_down_sync(0xffffffff,sign,offset);
        uniform+=__shfl_down_sync(0xffffffff,uniform,offset);
        rev+=__shfl_down_sync(0xffffffff,rev,offset);
    }
    if(k==0){
        long long stride=(long long)n*m;
        res[pos]=(1.+D+C)*.5;
        res[stride+pos]=D;
        res[2*stride+pos]=C;
        res[3*stride+pos]=(1.+sign)*.5;
        res[4*stride+pos]=(1.+uniform/1024.)*.5;
        res[5*stride+pos]=(1.+D+rev)*.5;
    }
}
"""
_kernel=cp.RawKernel(CODE,'compare')
NAMES=('test','D','C','sign','uniform','reverse')


def build(x):
    assert x.dtype==t.double and x.is_cuda
    h,i=x.sort(dim=1,descending=True,stable=True)
    w=h[:,:K]
    return x.contiguous(),i[:,:K].contiguous(),(w/w.sum(1,keepdim=True)).contiguous()


def prebuild(x):
    parts=[build(w) for w in x.split(256)]
    return x.contiguous(),t.cat([a[1] for a in parts]),t.cat([a[2] for a in parts])


def compare(qbank,pbank):
    q,u,a=qbank
    p,v,b=pbank
    n,m=len(q),len(p)
    assert q.shape[1]==p.shape[1] and max(n,m)*q.shape[1]<2**31
    out=t.empty((6,n,m),device=q.device,dtype=q.dtype)
    def cup(x):return cp.from_dlpack(x.detach())
    with cp.cuda.ExternalStream(t.cuda.current_stream().cuda_stream):
        _kernel(((n*m+3)//4,),(128,),tuple(map(cup,(q,p,u,v,a,b)))+
                (cp.int32(n),cp.int32(m),cp.int32(q.shape[1]),cup(out)))
    return dict(zip(NAMES,out.unbind(0)))


def literal(qbank,pbank):
    q,u,a=qbank
    p,v,b=pbank
    x=q.gather(1,u)[:,None,:,None]
    y=q[:,v][:,:,None,:]
    c=p.T[u].transpose(1,2)[:,:,:,None]
    d=p.gather(1,v)[None,:,None,:]
    w=a[:,None,:,None]*b[None,:,None,:]
    same=(u[:,None,:,None]==v[None,:,None,:])
    agree=(x*c+y*d)/((x+y)*(c+d))
    sign=(x-y).sign()*(c-d).sign()
    opposite=d.flip(-1)
    swap=(x*c+y*opposite)/((x+y)*(c+opposite))
    z=lambda k:(k*w).sum((-2,-1))
    return dict(test=z(t.where(same,1.,agree)),D=z(same),C=z(2*agree-1),
                sign=z(t.where(same,1.,.5+.5*sign)),uniform=t.where(same,1.,agree).mean((-2,-1)),
                reverse=z(t.where(same,1.,swap)))


def check_code(q,p):
    results=[]
    for x,y in [(q,p),(q,q),(q,t.full_like(p,1./p.shape[1])),(q[:1],p[:1])]:
        args=build(x),build(y)
        u=compare(*args)
        r=literal(*args)
        e={k:float((z-r[k]).abs().max()) for k,z in u.items()}
        assert max(e.values())<1e-10,e
        results.append(e)
    return results

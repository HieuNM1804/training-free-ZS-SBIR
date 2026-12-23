"""Ext-1 diagnostic. All coordinates, no approximation and no change to retrieval."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm
import cupy as cp
winner=cp.RawKernel(r'''
extern "C" __global__ void peak(const float* Q,const float* G,float* V,int* I,int N,int M,int L){
 const int lane=threadIdx.x&31;
 const int h=blockIdx.x*4+threadIdx.x/32;
 if(h>=N*M)return;
 const int i=h/M,j=h%M;
 float v=-1;int a=-1;
 for(int l=lane;l<L;l+=32){float t=Q[i*L+l]*G[j*L+l];if(t>v){v=t;a=l;}}
 for(int d=16;d;d>>=1){
 float u=__shfl_down_sync(0xffffffff,v,d);int b=__shfl_down_sync(0xffffffff,a,d);
 if(u>v||(u==v&&b<a)){v=u;a=b;}
 }
 if(lane==0){V[h]=v;I[h]=a;}
}''','peak')

def dominant(Q,G,K):
    n,m=K.shape;assert Q.is_contiguous() and G.is_contiguous() and Q.dtype==G.dtype==torch.float32
    v=torch.empty_like(K);a=torch.empty_like(K,dtype=torch.int)
    with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        winner(((n*m+3)//4,),(128,),tuple(np.uint64(t.data_ptr()) for t in [Q,G,v,a])+(np.int32(n),np.int32(m),np.int32(Q.size(1))))
    return a.long(),v

def summarize(y,D,w,g):
    b,n=y.shape;ix,j=y.nonzero(as_tuple=True);num=y.sum(1);k=y.cumsum(1)[ix,j];a=j+1-k
    def total(t):return t.double().new_zeros(b).index_add_(0,ix,t.double())/num
    def cost(t):return total(t.double()/(j+1))
    def prefix(t):return (t&~y).cumsum(1)[ix,j]
    def same(d):
        o=d.argsort(dim=1,stable=True);z=d.gather(1,o);r=(~y.gather(1,o)).cumsum(1)
        rb=torch.where(z==z.roll(1,1),0,r-(~y.gather(1,o)).long());rb[:,0]=0
        u=torch.zeros_like(r).scatter(1,o,r-rb.cummax(1).values)
        return u[ix,j]*(D[ix,j]>=0)
    equal=same(D);assert (equal<=a).all();P=D[ix,j]>=0;v=D==w;h=D==g
    neg=prefix(D>=0);non=a-neg;notw=prefix((D>=0)&~v);nw=~v[ix,j]
    z=[a,non*~P,non*P,neg*~P,neg*P-equal,equal,
       non*~P,non*P*nw,notw*~P,(notw*P-equal)*nw,equal*nw]
    for other in [~v&~h,v&~h,~v&h,v&h]:
        z.extend([a*(other[ix,j]&P),prefix(other&(D>=0))])
    offsets=torch.arange(b,device=y.device)*n
    u=(a-equal+offsets[ix]).sort().values-offsets[ix]
    gain=total(k.double()/(k+u)-k.double()/(j+1))
    return torch.stack([*[cost(t) for t in z],gain],1)

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    Q=rm.embed(c['q'].cuda(),T[0],mu,False).contiguous();G=rm.embed(c['g'].cuda(),T[1],mu,False).contiguous()
    W=Q.argmax(1);H=G.argmax(1);g=torch.as_tensor(r['g'],device='cuda',dtype=torch.long)
    y=g[torch.as_tensor(r['s'],device='cuda',dtype=torch.long)];rows=[];near=0;mx=0.
    for l in range(0,len(Q),64):
        a=slice(l,l+64);K=Q[a]@G.T;Y=y[a,None]==g[None,:];I,V=dominant(Q[a],G,K)
        if l%2048==0:
            print(l,flush=True)
            z,i=(Q[l]*G[::61]).max(1);torch.testing.assert_close(z,V[0,::61],atol=0,rtol=0);assert torch.equal(i,I[0,::61])
        near+=int((abs(2*V-K)<K*1e-5).sum());D=I.masked_fill(2*V<=K,-1)
        o=((1+K.cpu())*.5).topk(len(g),dim=1,sorted=True).indices.cuda()
        rows.append(summarize(Y.gather(1,o),D.gather(1,o),W[a,None],H[o]))
    x=torch.cat(rows);ref=np.load(io.META/'role_anova_ref.npz')['ap'][0]
    mx=abs(ref+x[:,0].cpu().numpy()-1).max();assert mx<1e-6
    assert x.isfinite().all() and x.min()>-1e-10
    A=x.new_zeros(25,x.size(1)).index_add_(0,y,x);print(A.sum(0)*100/len(y),near)
    np.savez_compressed(io.OUT/'role_winner_v2.npz',a=A.cpu().numpy(),n=y.bincount().cpu().numpy(),err=mx,near=near,code=io.sha(__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()

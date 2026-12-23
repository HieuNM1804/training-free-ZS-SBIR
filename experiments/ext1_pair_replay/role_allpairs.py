"""All actual inversions with fixed z ranking. Ext-1 analysis only."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm,role_winner_v2 as win
import cupy as cp

# One warp per positive and side. Inputs are permuted to the evaluator order.
src=r'''
extern "C" __global__ void pairs(const int* d,const bool* only,const bool* pos,
 const float* x,const float* y,const float* e,const long long* ij,
 const int m, float* out) {
 const int k=blockIdx.x, lane=threadIdx.x, p=ij[2*k]*m+ij[2*k+1];
 const int step=blockIdx.y?1:-1, lim=step>0?m-1-ij[2*k+1]:ij[2*k+1];
 float u[16]={0};
 for(int off=lane+1;off<=lim;off+=32){
  int n=p+step*off;if(pos[n])continue;
  bool a=d[p]>=0,b=d[n]>=0;
  u[0]+=1;u[1]+=!a&&!b;u[2]+=a&&!b;u[3]+=!a&&b;
  u[4]+=a&&b&&d[p]!=d[n];u[5]+=a&&b&&d[p]==d[n];u[6]+=(a&&b&&d[p]!=d[n]&&((d[p]<601)!=(d[n]<601)));
  if(a&&b&&d[p]!=d[n]){
   float q=x[p]-x[n],g=y[p]-y[n],r=e[p]-e[n];
   u[7]+=q>0&&g<0&&q+g<0;u[8]+=g>0&&q<0&&q+g<0;
   u[9]+=q<0&&g>0&&q+g>0;u[10]+=g<0&&q>0&&q+g>0;
   u[11]+=q>0;u[12]+=g>0;u[13]+=q;u[14]+=g;u[15]+=r;
  }
 }
 for(int j=0;j<16;j++){
  for(int z=16;z>0;z/=2)u[j]+=__shfl_down_sync(0xffffffff,u[j],z);
  if(!lane)out[(2*k+blockIdx.y)*16+j]=u[j];
 }
}'''
kernel=cp.RawKernel(src,'pairs')

def summarize(P,D,only,x,y,e,k,check=False):
    m=P.size(1);r=torch.arange(m,device=k.device).expand_as(P)
    ij=P.nonzero().contiguous();i,j=ij.T
    l=torch.where(P,-1,r).cummax(1).values[i,j];h=torch.where(P,m,r).flip(1).cummin(1).values.flip(1)[i,j]
    good=(l>=0)&(h<m);l=l.clamp_min(0);h=h.clamp_max(m-1)
    good=l.lt(j)&(P.cumsum(1)[i,j]<j+1)
    arr=x.new_empty(len(i),2,16)
    args=[D,only,P,x,y,e,ij];assert all(z.is_contiguous() for z in args)
    with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        kernel((len(i),2),(32,),tuple(np.uint64(z.data_ptr()) for z in args)+(np.int32(m),np.uint64(arr.data_ptr())))
    def direct(a,b,t):
        c=D[a,b];d=D[a,t];u=c>=0;v=d>=0;w=u&v&(c!=d)
        q=x[a,b]-x[a,t];g=y[a,b]-y[a,t];s=e[a,b]-e[a,t]
        return torch.stack([torch.ones_like(q),~u&~v,u&~v,~u&v,w,u&v&(c==d),w&((c<601)!=(d<601)),
              w&(q>0)&(g<0)&(q+g<0),w&(q<0)&(g>0)&(q+g<0),w&(q<0)&(g>0)&(q+g>0),
              w&(q>0)&(g<0)&(q+g>0),w&(q>0),w&(g>0),w*q,w*g,w*s],-1)
    if check:
        for b in good.nonzero().flatten()[::1501]:
            ns=(~P[i[b]]).nonzero().flatten()
            for sd,t in enumerate((ns[ns<j[b]],ns[ns>j[b]])):
                val=direct(i[b],j[b],t).double().sum(0)
                torch.testing.assert_close(val,arr[b,sd].double(),atol=.08,rtol=1e-5)
    n=P.sum(1);loss=(1-P.cumsum(1)[i,j].double()/(j+1))/n[i]
    uniform=1./torch.bincount(i[good],minlength=len(P))[i].double().clamp_min(1)
    w=torch.stack([loss,uniform])*good.double()
    data=torch.stack([torch.stack([direct(i,j,t) for t in (l,h)],1),arr/arr[:,:,:1].clamp_min(1)])
    return torch.einsum('wi,sijk->wsjk',w,data.double()),loss.sum()

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    Q=rm.embed(c['q'].cuda(),T[0],mu,False).contiguous();G=rm.embed(c['g'].cuda(),T[1],mu,False).contiguous()
    W=Q.argmax(1);H=G.argmax(1);g=torch.as_tensor(r['g'],device='cuda',dtype=torch.long)
    y=g[torch.as_tensor(r['s'],device='cuda',dtype=torch.long)]
    out=torch.zeros(25,2,2,2,16,device='cuda',dtype=torch.double);loss=out.new_zeros(25)
    for l in range(0,len(Q),64):
        a=slice(l,l+64);K=Q[a]@G.T;Y=y[a,None]==g[None,:];I,V=win.dominant(Q[a],G,K)
        D=I.masked_fill(2*V<=K,-1);only=(D==H[None,:])&(D!=W[a,None]);x=Q[a].gather(1,I).log()
        t=G.T.gather(0,I).log();e=K.log()-x-t
        assert e.isfinite().all()
        val=((1+K.cpu())*.5).topk(len(g),dim=1,sorted=True);o=val.indices.cuda();k=val.values.cuda()
        vals=[u.gather(1,o) for u in (Y,D.int(),only,x,t,e)]
        for j in y[a].unique().tolist():
            ix=y[a]==j
            A,L=summarize(*(u[ix].contiguous() for u in vals),k[ix],check=l%4096==0)
            out[j]+=A;loss[j]+=L
        if l%2048==0:print(l,flush=True)
    ref=np.load(io.OUT/'role_winner_v2.npz')['a'][:,0];np.testing.assert_allclose(ref,loss.cpu().numpy(),atol=1.e-8,rtol=0)
    np.testing.assert_allclose(out[:,0,1,0,1:6].cpu().numpy(),np.load(io.OUT/'role_winner_v2.npz')['a'][:,1:6],rtol=1e-6,atol=1.e-5)
    assert out.isfinite().all();print(out.sum(0)[0],flush=True)
    np.savez_compressed(io.OUT/'role_allpairs.npz',x=out.cpu().numpy(),loss=loss.cpu().numpy(),code=io.sha(__file__),win=io.sha(win.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()

"""Exact rank-pattern audit for mismatched MLP and attention, including ties."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm,route_symmetric as rs,route_mediated_ap as rk
import cupy

# One block per relevant item. Warp ballots count negative items for all sixteen
# strict order patterns and, separately, all patterns with at least one equality.
source=r"""
extern "C" __global__ void patterns(const float* scores, const int* truth,
  const int* ix, const int batch, const int gallery, int* out) {
  const int pair = blockIdx.x;
  const int i = ix[2*pair], p = ix[2*pair+1];
  const int tid = threadIdx.x, lane = tid&31, warp = tid/32;
  __shared__ int subtotals[8][32];
  int count = 0;
  float pos[4];
  #pragma unroll
  for(int k=0;k<4;k++) pos[k] = scores[(batch*k+i)*gallery+p];
  for(int j0=warp*32; j0<gallery; j0+=256){
    int j = j0+lane;
    bool valid = j<gallery && !truth[i*gallery+j];
    unsigned mask = __ballot_sync(0xffffffffu,valid);
    bool tie = false;
    #pragma unroll
    for(int k=0;k<4;k++){
      float s = j<gallery ? scores[(batch*k+i)*gallery+j] : 0.0f;
      bool eq = (s == pos[k]);
      tie |= eq;
      unsigned wrong = __ballot_sync(0xffffffffu,s>pos[k] || (eq && j<p));
      mask &= (lane & (1<<k)) ? wrong : ~wrong;
    }
    unsigned tied = __ballot_sync(0xffffffffu,tie);
    mask &= (lane&16) ? tied : ~tied;
    count += __popc(mask);
  }
  subtotals[warp][lane] = count;
  __syncthreads();
  if(tid<32){
    int result=0;
    #pragma unroll
    for(int r=0;r<8;r++) result+=subtotals[r][lane];
    out[32*pair+lane]=result;
  }
}"""

def counter(kernel,x,t,idx):
    assert x.dtype==torch.float32 and x.is_contiguous() and x.shape[0]==4
    _,batch,gallery=x.shape
    y=t.int().contiguous();j=idx.int().contiguous()
    out=torch.empty((len(j),32),device=x.device,dtype=torch.int32)
    with cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        kernel((len(j),),(256,),(cupy.from_dlpack(x),cupy.from_dlpack(y),cupy.from_dlpack(j),
            np.int32(batch),np.int32(gallery),cupy.from_dlpack(out)))
    return out

def reference(x,t,idx):
    d=torch.arange(x.size(2),device=x.device)
    a,b=idx.T;s=x[:,a,:]
    eq=s==x[:,a,b,None]
    bad=(s>x[:,a,b,None])|(eq&(d[None,:]<b[:,None]))
    pattern=(bad.int()*(2**torch.arange(4,device=x.device))[:,None,None]).sum(0)+16*eq.any(0)
    return torch.zeros((len(a),32),device=x.device,dtype=torch.int32).scatter_add_(1,pattern,(~t[a]).int())

def check(kernel):
    gen=torch.Generator().manual_seed(42)
    for n in (27,32,251,256,421,17099,17100):
        x=torch.randint(0,17,(4,3,n),generator=gen).float().cuda()
        t=torch.rand(3,n,generator=gen).cuda()>.5
        j=t.nonzero()[::max(1,n//32)]
        h=counter(kernel,x,t,j)
        torch.testing.assert_close(h,reference(x,t,j),atol=0,rtol=0)
    print('synthetic OK',flush=True)

def count_all(X,g,s,ref,kernel):
    y=g[s];G=len(g);rows=[];err=np.zeros(2)
    ranks=torch.arange(1,G+1,device=g.device,dtype=torch.long)
    b=torch.arange(32,device=g.device)
    cases=((b[:,None]>>torch.arange(4,device=g.device))&1).double()
    for l in range(0,len(y),64):
        sl=slice(l,l+64);x=X[:,sl].contiguous()
        t=y[sl,None]==g
        idx=t.nonzero();q,p=idx.T
        count=counter(kernel,x,t,idx)
        if l%1024==0:
            j=idx[::max(1,len(idx)//43)]
            torch.testing.assert_close(count[::max(1,len(idx)//43)],reference(x,t,j),atol=0,rtol=0)
        n=t.sum(1)
        assert (count.sum(1)==G-n[q]).all()
        order=x.argsort(dim=2,descending=True,stable=True)
        ok=t[None].expand_as(x).gather(2,order)
        rank=torch.empty_like(order).scatter_(2,order,ranks.expand_as(order))[:,q,p].T
        num=(~ok).cumsum(2)
        neg=torch.empty_like(order).scatter_(2,order,num)[:,q,p].T
        assert torch.equal((count.double()@cases).long(),neg)
        a=count.double()[:,:,None]*cases[None,:,:]/(n[q,None]*rank)[:,None,:]
        data=torch.cat([count.double()[:,:,None],a],2)
        totals=x.new_zeros((len(t),32,5),dtype=torch.double).index_add_(0,q,data)
        newAP=1-totals[:,:,1:].sum(1)
        lo,hi=ref[:,sl,2].T,ref[:,sl,3].T
        err[0]=max(err[0],float((lo-newAP).max()),float((newAP-hi).max()))
        err[1]=max(err[1],float(abs(newAP-ref[:,sl,0].T).max()))
        rows.append(totals.cpu())
        if l%4096==0:print(l,err,flush=True)
    assert err[0]<1.e-6
    v=torch.cat(rows)
    total=v.new_zeros((25,32,5)).index_add_(0,y.cpu(),v)
    print('pairs',float(total[:,:,0].sum()),'AP',1-total[:,:,1:].sum((0,1))/len(s),flush=True)
    return total.numpy(),err

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3)
    kernel=cupy.RawKernel(source,'patterns')
    check(kernel)
    r,c=nt.cached();T,mu=rm.bank(c)
    meta=io.OUT/'route_symmetric.npz';prior=np.load(meta)
    path=io.OUT/'route_mediated_ap.npz';rank=np.load(path)
    assert prior['code']==io.sha(rs.__file__) and rank['code']==io.sha(rk.__file__) and rank['sym']==io.sha(meta)
    V={}
    for k in ('q','g'):
        loc=io.META/('symmetric_'+k+'.pt');assert prior[k+'file']==io.sha(loc)
        a=torch.load(loc,map_location='cpu',mmap=True,weights_only=True)
        V[k]=[c[k].contiguous().cuda()]+[a[:,i].contiguous().cuda() for i in (1,2,3)]
    out={}
    for kind in ('z','v'):
        X=torch.empty((4,len(c['q']),len(c['g'])),device='cuda',dtype=torch.float32)
        for i in range(4):
            Q=V['q'][i];G=V['g'][i]
            if kind=='z':
                Q=rm.embed(Q,T[0],mu,False);G=rm.embed(G,T[1],mu,False)
            for a in range(0,len(Q),64):X[i,a:a+64]=Q[a:a+64]@G.T
            del Q,G
        loc=io.OUT/('route_mediated_ap_'+kind+'both.npz')
        assert io.sha(loc)==rank[kind+'bothfile'] and X.isfinite().all()
        ref=torch.from_numpy(np.load(loc)['x']).cuda()
        g=torch.from_numpy(r['g']).long().cuda();s=torch.from_numpy(r['s']).long().cuda()
        out[kind],out[kind+'err']=count_all(X,g,s,ref,kernel)
        del X
    np.savez_compressed(io.OUT/'route_xor.npz',**out,code=io.sha(__file__),cupy=cupy.__version__,
        nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),rank=io.sha(path),sym=io.sha(meta),
        ref=io.sha(io.OUT/'native_support.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()

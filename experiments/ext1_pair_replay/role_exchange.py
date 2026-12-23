"""All-order counterfactuals on native CLS, using source photos only after encoding."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm,route_symmetric as rs,route_xor as rx
import cupy

kernel_code=r"""
extern "C" __global__ void exchange(const float* X,const int* truth,const int* ix,
const int* peers,const int* num,const int W,const int L,const int N,const int G,const int offset,
int* out) {
  const int pair=blockIdx.x;
  const int i=ix[2*pair],q=i+offset,p=ix[2*pair+1];
  const int tid=threadIdx.x,lane=tid&31,warp=tid/32;
  __shared__ int partial[4][32][3];
  int total=0,redraw=0,raw=0;
  const int K=num[q];
  float ref[7];
  #pragma unroll
  for(int k=0;k<7;k++) ref[k]=X[(k*N+q)*G+p];
  for(int base=warp*32;base<G;base+=128){
    int j=base+lane;
    bool valid=j<G && !truth[i*G+j];
    bool strict=true,wrong=false,win[4];
    #pragma unroll
    for(int k=0;k<7;k++){
      float v=j<G ? X[(k*N+q)*G+j] : 0.0f;
      if(k<4)strict &= v>ref[k];
      if(k==0)wrong=v>ref[0] || (v==ref[0] && j<p);
      if(k==0 || k>=4)win[(k==0)?0:k-3]=v<ref[k];
    }
    unsigned group=__ballot_sync(0xffffffffu,valid);
    unsigned full=group;
    #pragma unroll
    for(int k=0;k<4;k++){
      unsigned w=__ballot_sync(0xffffffffu,win[k]);
      full &= (lane & (1<<k))?w:~w;
      if(k>0)group &= (lane & (1<<(k-1)))?w:~w;
    }
    raw+=__popc(full);
    unsigned errs=__ballot_sync(0xffffffffu,wrong);
    if(__all_sync(0xffffffffu,!valid || !wrong))continue;
    unsigned stable=__ballot_sync(0xffffffffu,strict);
    group &= errs & ((lane & 8) ? stable : ~stable);
    total+=__popc(group);
    for(int r=0;r<K;r++){
      int z=peers[q*W+r];
      bool correct=j<G && X[z*G+j]<X[z*G+p];
      unsigned other=__ballot_sync(0xffffffffu,correct);
      redraw+=__popc(group&other);
    }
  }
  partial[warp][lane][0]=raw;
  partial[warp][lane][1]=total;
  partial[warp][lane][2]=redraw;
  __syncthreads();
  if(tid<16){
    for(int k=0;k<3;k++){
      int sum=0;
      for(int w=0;w<4;w++) sum+=partial[w][lane][k];
      out[(pair*16+lane)*3+k]=sum;
    }
  }
}"""
def run_count(X,t,ij,peers,num,offset,kernel):
    B,G=t.shape;N=X.shape[1]
    assert X.is_contiguous() and X.dtype==torch.float32
    assert 7*N*G<2**31 and X.shape==(7,N,G)
    out=torch.empty((len(ij),16,3),device=X.device,dtype=torch.int32)
    data=[X,t.int().contiguous(),ij.int().contiguous(),peers,num]
    with cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        kernel((len(ij),),(128,),tuple(cupy.from_dlpack(u) for u in data)+tuple(np.int32(v) for v in
                (peers.shape[1],B,N,G,offset))+(cupy.from_dlpack(out),))
    return out

def direct(X,t,ij,s,offset):
    i,p=ij.T;q=i+offset;G=X.shape[2];d=torch.arange(G,device=X.device)
    a=X[:,q,:];v=X[:,q,p,None]
    error=(a[0]>v[0])|((a[0]==v[0])&(d<p[:,None]))
    full=(a[:4]>v[:4]).all(0)
    pos=(a<v)
    code=pos[4].long()+pos[5]*2+pos[6]*4
    u=code*2+pos[0].long();k=code+8*full
    n=[]
    for x,r in zip(q,p):
        m=(s==s[x]);m[x]=False
        n.append((X[0,m,:]<X[0,m,r][:,None]).sum(0))
    valid=~t[i]
    b=X.new_zeros((len(i),16),dtype=torch.int32)
    return torch.stack([b.scatter_add(1,u,valid.int()),b.scatter_add(1,k,(valid&error).int()),
             b.scatter_add(1,k,((valid&error)*torch.stack(n)).int())],2)

def prepare(s):
    CPU=s.cpu();z=torch.arange(len(CPU))
    rows=[z[(CPU==CPU[i])&(z!=i)] for i in range(len(s))]
    return torch.nn.utils.rnn.pad_sequence(rows,batch_first=True,padding_value=-1).int().cuda(),torch.tensor(list(map(len,rows)),device=s.device,dtype=torch.int32)

def check(kernel):
    gen=torch.Generator().manual_seed(42)
    for G in (23,32,99,128,973,17100):
        X=torch.randint(0,5,(7,9,G),generator=gen).float().cuda()
        s=torch.tensor([0,1,0,1,1,1,0,3,4],device='cuda');P,n=prepare(s)
        t=(torch.rand((6,G),generator=gen)>.3).cuda()
        ix=t.nonzero()[::max(1,G//8)]
        torch.testing.assert_close(run_count(X,t,ix,P,n,2,kernel),direct(X,t,ix,s,2),rtol=0,atol=0)
    print('synthetic OK',flush=True)

def count_all(X,g,s,kernel):
    P,n=prepare(s);y=g[s];G=len(g)
    rank=torch.arange(1,G+1,device=g.device)
    summary=torch.zeros((25,3,16,5),device='cuda',dtype=torch.double)
    samples=0
    for l in range(0,len(y),64):
        sl=slice(l,l+64);t=y[sl,None]==g
        a=t.nonzero();i,p=a.T;q=i+l
        z=run_count(X,t,a,P,n,l,kernel)
        if l%1024==0:
            step=max(1,len(a)//11)
            torch.testing.assert_close(z[::step],direct(X,t,a[::step],s,l),rtol=0,atol=0)
            samples+=len(a[::step])
        m=t.sum(1)
        ids=X[0,sl].argsort(dim=1,descending=True,stable=True)
        u=t.gather(1,ids)
        loc=torch.empty_like(ids).scatter_(1,ids,rank.expand_as(ids))[i,p]
        neg=torch.empty_like(ids).scatter_(1,ids,(~u).cumsum(1))[i,p]
        assert (z[:,:,0].sum(1)==G-m[i]).all() and (z[:,:,1].sum(1)==neg).all()
        assert (z[:,:,2]<=z[:,:,1]*n[q,None]).all()
        # group 0 other positives with redraws, group 1 other positives without redraws,
        # group 2 own photo. Columns 0,1 index the unrestricted four-way pattern.
        # Columns 2+ index the three substitutions plus the strict persistence flag.
        group=torch.where(p==s[q],2,(n[q]==0).long())
        raw,c,h=z.double().unbind(2)
        cost=c/(loc*m[i])[:,None]
        fields=torch.stack([raw,raw/((G-m[i])*m[i])[:,None],c,cost,h/(loc*m[i]*n[q].long().clamp_min(1))[:,None]],2)
        summary.view(75,16,5).index_add_(0,3*y[q]+group,fields)
        if l%4096==0:print(l,summary[:,:,:,3].sum().item(),flush=True)
    return summary.cpu().numpy(),samples

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);kernel=cupy.RawKernel(kernel_code,'exchange');check(kernel)
    r,c=nt.cached();T,mu=rm.bank(c)
    meta=io.OUT/'route_symmetric.npz';prior=np.load(meta)
    path=io.OUT/'route_xor.npz';prev=np.load(path)
    assert prior['code']==io.sha(rs.__file__) and prev['code']==io.sha(rx.__file__) and prev['sym']==io.sha(meta)
    V={}
    for k in ('q','g'):
        loc=io.META/('symmetric_'+k+'.pt');assert prior[k+'file']==io.sha(loc)
        a=torch.load(loc,map_location='cpu',mmap=True,weights_only=True)
        V[k]=[c[k].contiguous().cuda()]+[a[:,i].contiguous().cuda() for i in (1,2,3)]
    N=len(c['q']);G=len(c['g'])
    X=torch.empty((7,N,G),device='cuda')
    for i in [1,2,3,0]:
        Q=rm.embed(V['q'][i],T[0],mu,False);H=rm.embed(V['g'][i],T[1],mu,False)
        for j in range(0,N,64):X[i,j:j+64]=Q[j:j+64]@H.T
        del Q
        if i:del H
        print('state',i,flush=True)
    for k in (4,5,6):
        Q=rm.embed(V['q'][0],T[1],mu,False) if k==4 else (rm.embed(V['g'][0],T[0],mu,False) if k==5 else H)
        s=torch.from_numpy(r['s']).long().cuda()
        for j in range(0,N,64):
            a=Q[j:j+64] if k==4 else Q[s[j:j+64]]
            X[k,j:j+64]=a@H.T
        del Q
    del H
    assert all(b.isfinite().all() for u in X for b in u.split(128))
    g=torch.from_numpy(r['g']).long().cuda()
    x,samples=count_all(X,g,s,kernel)
    print('done',x[:,:,:,0].sum(),x[:,:,8:,3].sum()/N,flush=True)
    np.savez_compressed(io.OUT/'role_exchange.npz',x=x,samples=samples,code=io.sha(__file__),
        nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),sym=io.sha(meta),prior=io.sha(path),
        ref=io.sha(io.OUT/'native_support.npz'),gpu=torch.cuda.get_device_name(),cupy=cupy.__version__)
if __name__=='__main__':run()

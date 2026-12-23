from .tied_exact import io,freeze,torch,np,cp,normalize,ranks,score
ker=cp.RawKernel(r'''
extern "C" __global__ void solve(int* ids,int* lab,int* r,double* s,int* out){
 int a=blockIdx.x,h=a/98,k=a%98,b=h/800,i=ids[h],t=threadIdx.x,N=17100;if(i<0)return;
 r+=b*N;s+=(b*98+k)*N;int c=0;
 for(int j=t;j<N;j+=128)if(lab[j]!=lab[i]&&r[j]<r[i]&&s[j]<s[i])c++;
 for(int m=16;m;m>>=1)c+=__shfl_down_sync(0xffffffff,c,m);
 if(!(t%32))atomicAdd(out+a,c);
}''','solve')
@torch.inference_mode()
def run():
 io.setup();v,o,op,meta=freeze.cached('sketch');P=freeze.source('photo')[0]['visual'].cuda().double()
 _,gl,src=io.labels();Y=gl[src];lab=gl.int().cuda();rows=[];N=len(P)
 ix=torch.full((25,800),-1,dtype=torch.int32,device='cuda')
 for k in range(25):
    z=torch.where(gl==k)[0];ix[k,:len(z)]=z.cuda()
 for l in range(0,len(v),64):
    sl=slice(l,l+64);a=o['attention'][sl].cuda();b=a.mean(1);B=len(a);y=Y[sl].cuda()
    m=freeze.linear((v[sl].cuda()*a[...,None]).transpose(1,2).flatten(2),op).double()
    idx=b.argsort(dim=1,descending=True,stable=True)
    R=(m/b.double()[...,None]).gather(1,idx[:,:,None].expand_as(m)).cumsum(1)
    S=(normalize(torch.cat([R,m],1),dim=2).flatten(0,1)@P.T).view(B,98,N).contiguous()
    F=o['visual'][sl].cuda()@P.float().T;r=ranks(F);ids=ix[y];n=(ids>=0).sum(1);rr=r.gather(1,ids.long().clamp_min(0))
    c=torch.zeros(B,800,98,dtype=torch.int32,device='cuda')
    with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        ker((c.numel(),),(128,),tuple(cp.asarray(t) for t in (ids,lab,r,S,c)))
    mass=(c.double()/rr[:,:,None]).sum(1)/n[:,None]
    if l%2048==0:
        for i in (0,30,100):
            j=ids[0,i];mask=(r[0]<r[0,j])&(lab!=lab[j]);assert torch.equal((S[0,:,mask]<S[0,:,j,None]).sum(1),c[0,i].long())
        print(l,flush=True)
    def ap(t):
        h=lab[t]==y[:,None,None];return ((h.cumsum(2)/torch.arange(1,N+1,dtype=torch.float64,device='cuda'))*h).sum(2)/n[:,None]
    vals=torch.cat([ap(t.argsort(dim=2,descending=True,stable=True)) for t in S.split(8,dim=1)],1)
    rows.append(torch.cat([mass,vals,ap(F[:,None].argsort(dim=2,descending=True,stable=True)),ap(r[:,None].argsort(2))],1).cpu());del S
 np.savez_compressed(io.OUT/'single_ray.npz',x=torch.cat(rows).numpy(),code=io.sha(__file__),cache=meta['sha256'],gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()

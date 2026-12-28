"""Offline diagnostic worker. No file or label accepted for either modality."""
from .worker import (t,sys,json,Path,time,struct,sha256,CHECKPOINT_SHA,PIXELS,VisionTransformer,CLIP_MEAN,CLIP_STD,receive,restrict)
from .paths import encode,banks
@t.inference_mode()
def main():
    t.set_num_threads(1); t.manual_seed(42)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.cuda.set_per_process_memory_fraction(.94)
    ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt')
    assert sha256(ck.read_bytes()).hexdigest()==CHECKPOINT_SHA
    w=t.jit.load(str(ck),map_location='cpu').state_dict()
    a,err=banks(w)
    m=VisionTransformer(224,32,768,12,12,512)
    m.load_state_dict({k[7:]:v for k,v in w.items() if k.startswith('visual.')},strict=True)
    del w
    t.cuda.empty_cache()
    m=m.float().eval().requires_grad_(False).cuda()
    perm=t.randperm(49,generator=t.Generator().manual_seed(42)).cuda()
    mean,std=[t.tensor(v,device='cuda')[:,None,None]for v in (CLIP_MEAN,CLIP_STD)]

    import cupy as cp
    n,N=map(int,sys.argv[1:]);nk=15;K=2**(nk-1);ks=[1<<i for i in range(nk)]
    G=t.empty(32875,n,device='cuda');R=t.empty_like(G,dtype=t.int16)
    S=t.empty(nk,n,device='cuda');L=t.empty_like(S)
    def features(x):
        x=x.cuda().permute(0,3,1,2).contiguous().float()/255
        return encode(m,(x-mean)/std,perm)
    def table(x):
        p=(100*x).softmax(-1)
        v,i=x.topk(K,dim=-1,sorted=True)
        v=p.gather(1,i)
        s=v.cumsum(1)[:,[k-1 for k in ks]].T.contiguous()
        l=v.square().cumsum(1)[:,[k-1 for k in ks]].T.contiguous().sqrt()
        return p,i,v,s,l
    def gallery(x,i):
        p,j,v,s,l=table(x)
        r=t.full_like(p,32767,dtype=t.int16)
        r.scatter_(1,j,t.arange(K,device='cuda',dtype=t.int16).expand(len(j),-1))
        G[:,i:i+8]=p.T;R[:,i:i+8]=r.T;S[:,i:i+8]=s;L[:,i:i+8]=l
    op=cp.RawKernel(r'''
    extern "C" __global__ void accum(const float *__restrict__ g, const short *__restrict__ r, const int *__restrict__ idx, const float *__restrict__ q, float *out, int n){
        int p=blockIdx.x*blockDim.x+threadIdx.x;
        if (p>=n) return;
        float sums[15]={};
        for(int j=blockIdx.y;j<16384;j+=gridDim.y){
            int addr=idx[j]*n+p;
            int rank=max((int)r[addr],j);
            float v=g[addr]*q[j];
            #pragma unroll
            for(int k=0;k<15;k++) if(rank<(1<<k)) sums[k]+=v;
        }
        #pragma unroll
        for(int k=0;k<15;k++) out[(blockIdx.y*15+k)*n+p]=sums[k];
    }''','accum')
    stream=cp.cuda.ExternalStream(t.cuda.current_stream().cuda_stream)
    buf=t.empty(32,nk,n,device='cuda')
    def retrieve_one(x,check=False):
        _,h=features(x);txt=h[0]@a[0].T
        p,i,v,s,l=table(txt[:1]);ix=i.int()
        op(((n+127)//128,32),(128,),tuple(cp.uint64(z.data_ptr()) for z in (G,R,ix,v,buf))+(cp.int32(n),),stream=stream)
        num=buf.sum(0);dot=num/(S*s);cos=num/(L*l)
        dot[0]=cos[0]=(R[ix[0,0].long()]==0).float()
        if check:
            for row,k in enumerate(ks):
                j=i[0,:k];vs=v[0,:k];gs=G[j,:8]*(R[j,:8]<k)
                for ref,scores,mode in [((G[:,:8]*(R[:,:8]<k)).sum(0),dot,1),((G[:,:8]*(R[:,:8]<k)).norm(dim=0),cos,2)]:
                    expected=(vs/vs.norm(p=mode))@(gs/ref)
                    assert (expected-scores[row,:8]).abs().max()<2e-5, (k,mode,expected,scores[row,:8])
        return t.cat((dot,cos)).cpu().numpy().tobytes()
    f=t.ones((8,224,224,3),dtype=t.uint8)
    gallery(features(f)[1][:,0]@a[1].T,0);retrieve_one(f[:1])
    meta=dict(model=CHECKPOINT_SHA,device=t.cuda.get_device_name(),pad=err,alloc=t.cuda.max_memory_allocated(),torch=t.__version__,ks=ks)
    meta['denied']=restrict();print(json.dumps(meta),flush=True)
    for i in range(0,n,8):gallery(features(receive(8*PIXELS))[1][:n-i,0]@a[1].T,i)
    for j in range(N):
        sys.stdout.buffer.write(retrieve_one(receive(PIXELS),j==0));sys.stdout.buffer.flush()
if __name__=='__main__':main()



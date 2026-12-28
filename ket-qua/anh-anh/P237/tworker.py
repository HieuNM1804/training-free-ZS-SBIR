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

    n,N=map(int,sys.argv[1:]);kd,kc=json.loads(Path('choice.json').read_text())
    ks=[kd,kc];K=max(ks)
    params=[(b,0)for b in [1,2,4,8,16,32,48,64,80,90,100,110,120,128,160,192,256]]+[(100,r)for r in [.25,.5,1,2,4,8]]
    M=len(params);M2=M*2
    G=t.empty(32875,n,device='cuda');R=t.empty_like(G,dtype=t.int32)
    norms=t.empty(M2,n,device='cuda');weights=t.empty_like(norms)
    beta,alpha=t.tensor(params,device='cuda').T.contiguous()[:,:,None,None]
    beta=beta.float();alpha=alpha.float()
    ranks=t.arange(1,K+1,dtype=t.float32,device='cuda').log()
    def features(x):
        x=x.cuda().permute(0,3,1,2).contiguous().float()/255
        return encode(m,(x-mean)/std,perm)
    def table(x):
        v,i=x.topk(K,dim=-1,sorted=True)
        v=v-v[:,:1]
        e=(beta*v[None]-alpha*ranks).exp()
        norm=t.cat((e[:,:,:kd].sum(2),e[:,:,:kc].norm(dim=2)))
        return i,v,e,norm
    def gallery(x,i):
        j,v,e,norm=table(x)
        r=t.full_like(x,40000,dtype=t.int32)
        r.scatter_(1,j,t.arange(K,device='cuda',dtype=t.int32).expand(len(j),-1))
        G[:,i:i+8]=(x-x.gather(1,j[:,:1])).T;R[:,i:i+8]=r.T;norms[:,i:i+8]=norm
    M2=2*M
    src=r'''
    extern "C" __global__ void accum(const float *__restrict__ g, const int *__restrict__ r, const int *__restrict__ idx, const float *__restrict__ q, float *out, int n){
        int p=blockIdx.x*blockDim.x+threadIdx.x;
        if(p>=n) return;
        float sums[MM]={};
        for(int j=blockIdx.y;j<KMAX;j+=gridDim.y){
            int addr=idx[j]*n+p,gr=r[addr];
            int rank=max(gr,j);
            if(rank>=KMAX)continue;
            float x=g[addr]+q[j];
            float y=logf(float(gr+1)*float(j+1));
            BODY
        }
        #pragma unroll
        for(int k=0;k<MM;k++) out[(blockIdx.y*MM+k)*n+p]=sums[k];
    }'''
    body=''
    for u,(b,al)in enumerate(params):
        body+=f'float f{u}=__expf({float(b)}f*x-{float(al)}f*y); if(rank<{kd})sums[{u}]+=f{u};if(rank<{kc})sums[{M+u}]+=f{u};\n'
    op=cp.RawKernel(src.replace('BODY',body).replace('KMAX',str(K)).replace('MM',str(M2)),'accum')
    stream=cp.cuda.ExternalStream(t.cuda.current_stream().cuda_stream)
    blocks=min(K,16)
    buf=t.empty(blocks,M2,n,device='cuda')
    def retrieve_one(x,check=False):
        _,h=features(x);txt=h[0]@a[0].T
        i,v,e,norm=table(txt[:1]);ix=i.int()
        op(((n+127)//128,blocks),(128,),tuple(cp.uint64(z.data_ptr()) for z in (G,R,ix,v,buf))+(cp.int32(n),),stream=stream)
        out=buf.sum(0)/(norms*norm)
        if check:
            for method,keep in enumerate(ks):
                j=i[0,:keep];gs=G[j,:8];gr=R[j,:8]
                for u,(b,al)in enumerate(params):
                    k=method*M+u
                    ref=(e[u,0,:keep]@((gs*b-al*(gr.float()+1).log()).exp()*(gr<keep)))/(norm[k]*norms[k,:8])
                    assert (ref-out[k,:8]).abs().max()<3e-5,(ref,out[k,:8])
        return out.cpu().numpy().tobytes()
    f=t.ones((8,224,224,3),dtype=t.uint8)
    gallery(features(f)[1][:,0]@a[1].T,0);retrieve_one(f[:1])
    meta=dict(model=CHECKPOINT_SHA,device=t.cuda.get_device_name(),pad=err,alloc=t.cuda.max_memory_allocated(),torch=t.__version__,ks=ks,params=params)
    meta['denied']=restrict();print(json.dumps(meta),flush=True)
    for i in range(0,n,8):gallery(features(receive(8*PIXELS))[1][:n-i,0]@a[1].T,i)
    for j in range(N):
        sys.stdout.buffer.write(retrieve_one(receive(PIXELS),j==0));sys.stdout.buffer.flush()
if __name__=='__main__':main()




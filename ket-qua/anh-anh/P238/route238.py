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

    n,N=map(int,sys.argv[1:3]);beta,bc=map(int,sys.argv[3:])
    def features(x):
        x=x.cuda().permute(0,3,1,2).contiguous().float()/255
        return encode(m,(x-mean)/std,perm)
    def sparse(x):
        v,j=x.topk(256,dim=-1)
        return t.zeros_like(x).scatter_(-1,j,t.nn.functional.normalize((bc*v).softmax(-1),dim=-1))
    def scaled(x,y):
        return (x-x.mean(-1,True))*y.std()/x.std()
    raw,route,base,tuned,cos=[t.empty((n,d),device='cuda') for d in (512,512,32875,32875,32875)]
    def gallery(f,i):
        native,h=f;v=h[:n-i,0];g=v@a[1].T
        for u,z in zip((raw,route,base,tuned,cos),(native[:n-i],v,(100*g).softmax(-1),(beta*g).softmax(-1),sparse(g))):u[i:i+8]=z
    def retrieve_one(x,check=False):
        q,h=features(x);v=h[0];g=v@a[0].T
        pair=t.stack([scaled(g[0],g[2]),scaled(g[2],g[0])])
        out=t.cat([q@raw.T,v@route.T,(100*g).softmax(-1)@base.T,(beta*g).softmax(-1)@tuned.T,sparse(g)@cos.T,(beta*pair).softmax(-1)@tuned.T])
        return out.cpu().numpy().tobytes()
    f=t.ones((8,224,224,3),dtype=t.uint8)
    gallery(features(f),0);retrieve_one(f[:1])
    meta=dict(model=CHECKPOINT_SHA,device=t.cuda.get_device_name(),pad=err,alloc=t.cuda.max_memory_allocated(),torch=t.__version__,beta=beta,bc=bc)
    meta['denied']=restrict();print(json.dumps(meta),flush=True)
    for i in range(0,n,8):gallery(features(receive(8*PIXELS)),i)
    for j in range(N):
        sys.stdout.buffer.write(retrieve_one(receive(PIXELS),j==0));sys.stdout.buffer.flush()
if __name__=='__main__':main()




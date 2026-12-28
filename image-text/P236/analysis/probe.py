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
    n,N=map(int,sys.argv[1:]);G=t.empty(n,32896,device='cuda');V=t.empty(2,n,512,device='cuda')
    def features(x):
        x=x.cuda().permute(0,3,1,2).contiguous().float()/255
        return encode(m,(x-mean)/std,perm)
    features(t.ones((8,224,224,3),dtype=t.uint8))
    meta=dict(model=CHECKPOINT_SHA,device=t.cuda.get_device_name(),pad=err,alloc=t.cuda.max_memory_allocated(),torch=t.__version__)
    meta['denied']=restrict();print(json.dumps(meta),flush=True)
    for i in range(0,n,8):
        w0,h=features(receive(8*PIXELS));r=h[:n-i,0]
        V[0,i:i+8]=w0[:n-i];V[1,i:i+8]=r
        G[i:i+8]=t.nn.functional.pad((100*(r@a[1].T)).softmax(-1),(0,21))
    norm=G.norm(dim=1)
    for j in range(N):
        native,h=features(receive(PIXELS));h=h[0]
        text=t.cat([h@a[0].T,h[[0,7]]@a[2].T,h[:1]@a[3].T])
        q=t.nn.functional.pad((100*text).softmax(-1),(0,21))
        dot=q@G.T;cos=dot/(q.norm(dim=1)[:,None]*norm)
        raw=t.cat([native@V[0].T,h[[0,1,2,4,7]]@V[1].T,dot,cos])
        def emit(tensor):sys.stdout.buffer.write(tensor.contiguous().cpu().numpy().tobytes())
        emit(raw);emit(text.topk(10,dim=1).indices.int());sys.stdout.buffer.flush()
if __name__=='__main__':main()

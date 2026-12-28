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
    n,N=map(int,sys.argv[1:]);G=t.empty(n,32896,device='cuda');L=t.empty_like(G)
    def features(x):
        x=x.cuda().permute(0,3,1,2).contiguous().float()/255
        return encode(m,(x-mean)/std,perm)
    features(t.ones((8,224,224,3),dtype=t.uint8))
    meta=dict(model=CHECKPOINT_SHA,device=t.cuda.get_device_name(),pad=err,alloc=t.cuda.max_memory_allocated(),torch=t.__version__)
    meta['denied']=restrict();print(json.dumps(meta),flush=True)
    def pair(text):
        s=t.nn.functional.pad((100*text).softmax(-1),(0,21))
        l=t.nn.functional.pad(t.nn.functional.normalize(text-text.mean(-1,keepdim=True),dim=-1),(0,21))
        return s,l*s.norm(dim=1,keepdim=True)
    for i in range(0,n,8):
        w0,h=features(receive(8*PIXELS));r=h[:n-i,0]
        G[i:i+8],L[i:i+8]=pair(r@a[1].T)
    norm=G.norm(dim=1)
    for j in range(N):
        native,h=features(receive(PIXELS));h=h[0];text=h[:1]@a[0].T
        q,l=pair(text);dot=t.cat([v@g.T for g in (G,L)for v in(q,l)])
        cos=dot/(q.norm(dim=1)[:,None]*norm)
        raw=t.cat([dot,cos]);assert raw.isfinite().all()
        sys.stdout.buffer.write(raw.contiguous().cpu().numpy().tobytes());sys.stdout.buffer.flush()
if __name__=='__main__':main()

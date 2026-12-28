"""Offline diagnostic worker. No file or label accepted for either modality."""
from .worker import (t,sys,json,Path,time,struct,sha256,CHECKPOINT_SHA,PIXELS,VisionTransformer,CLIP_MEAN,CLIP_STD,receive,restrict)
from .paths import encode,banks,BOX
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
    raw=t.empty((n,512),device='cuda');base,original=[t.empty((n,20931),device='cuda') for _ in range(2)]
    def prob(h,j):return (90*(h@a[j].T)).softmax(-1)
    ix=t.tensor(BOX,device='cuda');tail=t.ones(20931,device='cuda');tail[ix]=0
    inside=1-tail
    txt=t.nn.functional.normalize(a[0]-a[0].mean(0),dim=1)
    parent=ix[(txt@txt[ix].T).argmax(-1)]
    cols=t.where(tail>0)[0];flipped=parent.clone()
    flipped[cols]=parent[cols[t.randperm(len(cols),device='cuda')]]
    def gallery(f,i):
        native,v=f;raw[i:i+8]=native[:n-i];base[i:i+8]=(90*(v[:n-i,0]@a[1].T)).softmax(-1)
    def retrieve_one(x,check=False):
        if len(x)!=1:raise ValueError('single sketch only')
        q,h=features(x);u=(90*(h[:,0]@a[0].T)).softmax(-1)
        def residual(link):return (u-u[:,link]*tail).clamp_min(0.)
        v=t.cat([u,residual(parent),u*inside,residual(flipped),u*((u>u[:,parent])|inside.bool())])
        out=t.cat([q@raw.T,v@base.T])
        return out.cpu().numpy().tobytes()
    f=t.ones((8,224,224,3),dtype=t.uint8)
    gallery(features(f),0);retrieve_one(f[:1])
    meta=dict(model=CHECKPOINT_SHA,device=t.cuda.get_device_name(),pad=err,alloc=t.cuda.max_memory_allocated(),torch=t.__version__,beta=beta,bc=bc)
    meta['denied']=restrict();print(json.dumps(meta),flush=True)
    for i in range(0,n,8):gallery(features(receive(8*PIXELS)),i)
    for j in range(N):
        sys.stdout.buffer.write(retrieve_one(receive(PIXELS),j==0));sys.stdout.buffer.flush()
if __name__=='__main__':main()




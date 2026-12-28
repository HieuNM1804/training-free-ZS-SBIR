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
    frozen=Path(__file__).resolve().parents[2]
    bankfile=frozen/('frozen'+__import__('os').environ['CUDA_VISIBLE_DEVICES']+'.pt')
    if sys.argv[1]=='prepare':
        computed=banks(w)
        t.save(computed,bankfile)
        print('text bank ready',bankfile,flush=True)
        return
    a,err=t.load(bankfile,weights_only=True,map_location='cuda:0')
    m=VisionTransformer(224,32,768,12,12,512)
    m.load_state_dict({k[7:]:v for k,v in w.items() if k.startswith('visual.')},strict=True)
    del w
    t.cuda.empty_cache()
    m=m.float().eval().requires_grad_(False).cuda()
    perm=None
    mean,std=[t.tensor(v,device='cuda')[:,None,None]for v in (CLIP_MEAN,CLIP_STD)]

    n,N=map(int,sys.argv[1:3]);beta,bc=map(int,sys.argv[3:])
    def features(x):
        x=x.cuda().permute(0,3,1,2).contiguous().float()/255
        return encode(m,(x-mean)/std,perm)
    raw=t.empty((n,512),device='cuda');base=t.empty((n,32875),device='cuda')
    def gallery(f,i):
        native,v=f;raw[i:i+8]=native[:n-i]
        base[i:i+8]=(beta*(v@a.T)).softmax(-1)[:n-i]
    def retrieve_one(x,check=False):
        if len(x)!=1:raise ValueError('single sketch only')
        q,h=features(x)
        dd=h@a.T
        j=dd[0].topk(32).indices
        dot=a@a[j].T
        numer=dd.T+dd[:,j]
        diag=t.arange(len(a),device=a.device)[:,None]==j[None]
        L=numer/(2+2*dot).clamp_min(1e-6).sqrt()
        def score(u,omit=True):
            if omit:u=u.masked_fill(diag,-t.inf)
            return t.logsumexp(beta*u,1)[None]/beta
        logits=t.cat([dd,score(L),score(numer*.5),score(numer/(2+2*dot.roll(1,0)).clamp_min(1e-6).sqrt()),score(L,False),L.masked_fill(diag,-t.inf).amax(1)[None]])
        weights=(beta*logits).softmax(-1)
        out=t.cat([q@raw.T,weights@base.T])
        info=weights.topk(32).indices
        return out.cpu().numpy().tobytes()+info.int().cpu().numpy().tobytes()
    f=t.ones((8,224,224,3),dtype=t.uint8)
    gallery(features(f),0);retrieve_one(f[:1])
    meta=dict(model=CHECKPOINT_SHA,device=t.cuda.get_device_name(),pad=err,alloc=t.cuda.max_memory_allocated(),torch=t.__version__,beta=beta,bc=bc)
    meta['denied']=restrict();print(json.dumps(meta),flush=True)
    for i in range(0,n,8):gallery(features(receive(8*PIXELS)),i)
    for j in range(N):
        sys.stdout.buffer.write(retrieve_one(receive(PIXELS),j==0));sys.stdout.buffer.flush()
if __name__=='__main__':main()








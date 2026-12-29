"""Offline diagnostic worker. No file or label accepted for either modality."""
from .worker import (t,sys,json,Path,time,struct,sha256,CHECKPOINT_SHA,PIXELS,VisionTransformer,CLIP_MEAN,CLIP_STD,receive,restrict)
from .paths import center,banks
from torch.nn import functional as F
def encode(v,rgb,perm):
    seq=v.conv1(rgb).flatten(2).transpose(1,2)
    seq=t.cat((v.class_embedding.expand(len(seq),1,-1),seq),1)
    seq=v.ln_pre(seq+v.positional_embedding).permute(1,0,2)
    blocks=v.transformer.resblocks
    assert len(blocks)==12 and seq.shape[0]==50
    for b in blocks[:10]:seq=b(seq)
    first=blocks[10].ln_1(seq)[1:].transpose(0,1)
    second=blocks[11].ln_1(blocks[10](seq))[1:].transpose(0,1)
    return F.normalize(first,dim=-1),F.normalize(second,dim=-1)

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
    def process(x):
        a,w=features(x)
        return t.cat((a.flatten(1),w.flatten(1)),1).cpu().numpy().tobytes()
    for j in (1,32,N%32 or 1):process(t.ones((j,224,224,3),dtype=t.uint8))
    meta=dict(sha=CHECKPOINT_SHA,gpu=t.cuda.get_device_name(),torch=t.__version__,alloc=t.cuda.max_memory_allocated(),denied=restrict())
    print(json.dumps(meta),flush=True)
    for j in range(0,N,32):
        sys.stdout.buffer.write(process(receive(PIXELS*min(32,N-j))));sys.stdout.buffer.flush()
    for j in range(n):
        sys.stdout.buffer.write(process(receive(PIXELS)));sys.stdout.buffer.flush()
if __name__=='__main__':main()

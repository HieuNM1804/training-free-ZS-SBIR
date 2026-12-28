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
    w=m.conv1.weight.flatten(1).double();Q,R=t.linalg.qr(w.T,mode='reduced')
    o=(Q.T@Q-t.eye(768,device=w.device)).abs().max().item();e=(w.T-Q@R).abs().max().item();r=int(t.linalg.matrix_rank(w))
    assert max(o,e)<1e-9 and r==768
    gen=t.Generator().manual_seed(42);perm=t.cat([Q,Q[t.randperm(3072,generator=gen)]],dim=1).float()
    del w,Q,R
    mean,std=[t.tensor(v,device='cuda')[:,None,None]for v in (CLIP_MEAN,CLIP_STD)]

    n,N=map(int,sys.argv[1:3]);beta,bc=map(int,sys.argv[3:])
    def features(x):
        x=x.cuda().permute(0,3,1,2).contiguous().float()/255
        return encode(m,(x-mean)/std,perm)
    def readout(x):
        assert x.shape==(1,224,224,3)
        v=features(x);assert v.shape==(4,) and v.dtype==t.float32
        return v.cpu().numpy().tobytes()
    readout(t.ones((1,224,224,3),dtype=t.uint8))
    meta=dict(orth=o,err=e,rank=r,model=CHECKPOINT_SHA,device=t.cuda.get_device_name(),pad=err,alloc=t.cuda.max_memory_allocated(),torch=t.__version__,beta=beta,bc=bc)
    meta['denied']=restrict();print(json.dumps(meta),flush=True)
    for j in range(N):
        sys.stdout.buffer.write(readout(receive(PIXELS)));sys.stdout.buffer.flush()
if __name__=='__main__':main()

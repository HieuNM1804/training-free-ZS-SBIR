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
        _,h=features(receive(PIXELS));q=(100*(h[0,:1]@a[0].T)).softmax(-1)
        q=t.nn.functional.pad(q,(0,21));dot=q@G.T;cos=dot/(q.norm()*norm)
        sys.stdout.buffer.write(t.cat([dot,cos,norm[None]]).cpu().numpy().tobytes());sys.stdout.buffer.flush()
        # Score already fixed. Explain two results without any subsequent changes.
        i,j=struct.unpack('<ii',sys.stdin.buffer.read(8))
        z=q*G[[i,j]];s,idx=z.max(1);win=idx[0];runner=idx[1]
        emit=t.stack([s[0]/dot[0,i],s[1]/dot[0,j],z[1,win],z[0,runner],win,runner,q[0,win],G[i,win],G[j,win],z[0,win],z[1,runner],q.norm()])
        sys.stdout.buffer.write(emit.cpu().numpy().tobytes());sys.stdout.buffer.flush()
if __name__=='__main__':main()

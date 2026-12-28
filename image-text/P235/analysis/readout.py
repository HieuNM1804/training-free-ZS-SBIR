"""Offline diagnostic worker. No file or label accepted for either modality."""
from .worker import (t,sys,json,Path,time,struct,sha256,CHECKPOINT_SHA,PIXELS,VisionTransformer,CLIP_MEAN,CLIP_STD,receive,restrict)
from .paths import encode,banks
@t.inference_mode()
def main():
    t.set_num_threads(1); t.manual_seed(42)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.cuda.set_per_process_memory_fraction(.083)
    ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt')
    assert sha256(ck.read_bytes()).hexdigest()==CHECKPOINT_SHA
    w=t.jit.load(str(ck),map_location='cpu').state_dict()
    a,err=banks(w)
    z=w['ln_final.bias']; w['ln_final.bias']=t.zeros_like(z)
    b,err2=banks(w); w['ln_final.bias']=z
    m=VisionTransformer(224,32,768,12,12,512)
    m.load_state_dict({k[7:]:v for k,v in w.items() if k.startswith('visual.')},strict=True)
    del w
    t.cuda.empty_cache()
    m=m.float().eval().requires_grad_(False).cuda()
    perm=t.randperm(49,generator=t.Generator().manual_seed(42)).cuda()
    mean,std=[t.tensor(v,device='cuda')[:,None,None]for v in (CLIP_MEAN,CLIP_STD)]
    def probe(x):
        assert len(x) in (1,8) and x.dtype==t.uint8
        v=x.cuda().permute(0,3,1,2).contiguous().float()/255
        _,f=encode(m,(v-mean)/std,perm)
        r=t.stack(f,1)
        def readout(bank):
            logits=100*(r@bank.T)
            p=logits.softmax(-1)
            vals,ids=logits.topk(10,dim=-1)
            return t.cat([ids.float(),p.norm(dim=-1,keepdim=True),vals[...,:1]-vals[...,1:2]],-1)
        return t.stack([readout(k)for k in a+b],1).contiguous().cpu().numpy().tobytes()
    probe(t.ones((8,224,224,3),dtype=t.uint8));probe(t.ones((1,224,224,3),dtype=t.uint8))
    meta=dict(model=CHECKPOINT_SHA,device=t.cuda.get_device_name(),pad=[err,err2],alloc=t.cuda.max_memory_allocated(),torch=t.__version__)
    meta['denied']=restrict()
    print(json.dumps(meta),flush=True)
    for n,count in ((8,2138),(1,14179)):
        for i in range(count):
            sys.stdout.buffer.write(probe(receive(PIXELS*n)))
            sys.stdout.buffer.flush()
if __name__=='__main__':main()

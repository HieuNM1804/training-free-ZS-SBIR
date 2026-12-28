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
    z=w['ln_final.bias']; w['ln_final.bias']=t.zeros_like(z)
    b,err2=banks(w); w['ln_final.bias']=z
    m=VisionTransformer(224,32,768,12,12,512)
    m.load_state_dict({k[7:]:v for k,v in w.items() if k.startswith('visual.')},strict=True)
    del w
    t.cuda.empty_cache()
    m=m.float().eval().requires_grad_(False).cuda()
    perm=t.randperm(49,generator=t.Generator().manual_seed(42)).cuda()
    mean,std=[t.tensor(v,device='cuda')[:,None,None]for v in (CLIP_MEAN,CLIP_STD)]
    n=17100
    gallery=t.empty(5,n,32896,device='cuda');visual=t.empty(3,n,512,device='cuda')
    def outputs(x,side):
        v=x.cuda().permute(0,3,1,2).contiguous().float()/255
        _,f=encode(m,(v-mean)/std,perm)
        r=t.stack([f[2],f[0],f[3]],1)
        u=100*(r@a[side].T);v=100*(r[:,0]@b[side].T);o=100*(r[:,0]@a[1-side].T)
        z=t.cat((u,v[:,None],o[:,None]),1).softmax(-1)
        return t.stack([f[4],f[2],f[0]],1),t.nn.functional.pad(z,(0,21))
    outputs(t.ones((1,224,224,3),dtype=t.uint8),0)
    meta=dict(model=CHECKPOINT_SHA,device=t.cuda.get_device_name(),pad=[err,err2],alloc=t.cuda.max_memory_allocated(),torch=t.__version__)
    meta['denied']=restrict();print(json.dumps(meta),flush=True)
    for i in range(0,n,8):
        sz=min(8,n-i);v,z=outputs(receive(8*PIXELS),1)
        visual[:,i:i+sz]=v[:sz].transpose(0,1);gallery[:,i:i+sz]=z[:sz].transpose(0,1)
    norms=gallery.norm(dim=-1)
    pairs=[(0,0),(1,0),(0,1),(1,1),(2,0),(0,2),(3,0),(0,3),(4,0),(0,4)]
    for j in range(int(sys.argv[1])):
        v,q=outputs(receive(PIXELS),0)
        a0=[h@x for h,x in zip(visual,v[0])]
        r=q[0].norm(dim=-1)
        many=gallery[0]@q[0].T.contiguous()
        for k,l in pairs:
            dot=many[:,k] if l==0 else gallery[l]@q[0,k];a0.extend((dot,dot/(r[k]*norms[l])))
        sys.stdout.buffer.write(t.stack(a0).contiguous().cpu().numpy().tobytes());sys.stdout.buffer.flush()
if __name__=='__main__':main()

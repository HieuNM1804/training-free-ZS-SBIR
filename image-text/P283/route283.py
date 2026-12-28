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
    a,err,pool,cond=banks(w)
    m=VisionTransformer(224,32,768,12,12,512)
    m.load_state_dict({k[7:]:v for k,v in w.items() if k.startswith('visual.')},strict=True)
    del w
    t.cuda.empty_cache()
    m=m.float().eval().requires_grad_(False).cuda()
    perm=t.eye(12)
    for _ in range(12):
        vec=t.randn(12,1);vec-=vec.mean();vec/=vec.norm();perm=(t.eye(12)-2*vec@vec.T)@perm
    assert (perm.sum(0)-1).abs().max()<1e-5
    perm=perm.cuda()
    mean,std=[t.tensor(v,device='cuda')[:,None,None]for v in (CLIP_MEAN,CLIP_STD)]

    n,N=map(int,sys.argv[1:3]);beta,bc=map(int,sys.argv[3:])
    def features(x):
        x=x.cuda().permute(0,3,1,2).contiguous().float()/255
        return encode(m,(x-mean)/std,perm)
    raw=t.empty((n,512),device='cuda');base=t.empty((n,32875),device='cuda')
    def gallery(f,i):
        native,v=f;raw[i:i+8]=native[:n-i];base[i:i+8]=(90*(v[:n-i,0]@a[1].T)).softmax(-1)
    shuffled=t.randperm(256,generator=t.Generator().manual_seed(42)).cuda()
    average=pool.mean(0,keepdim=True)
    def retrieve_one(x,check=False):
        if len(x)!=1:raise ValueError('single sketch only')
        q,h=features(x);v=h[0];z=90*(v@a[0].T)
        logits,j=z[0].topk(256);E=pool[j]
        row=logits.expand(256,-1).clone();row.fill_diagonal_(-t.inf)
        other=row.softmax(-1)@E
        same=logits.softmax(-1)@E
        ctx=t.cat([other,same.expand_as(E),other[shuffled],average.expand_as(E)])
        codes=cond(j.repeat(4),ctx)
        zz=t.cat([logits[None],(90*(codes@v.T)).reshape(4,256)])
        g=t.zeros(6,z.shape[1],device=z.device);g[0]=z[0].softmax(-1);g[1:,j]=zz[[1,0,2,3,4]].softmax(-1)
        out=t.cat([q@raw.T,g@base.T])
        return out.cpu().numpy().tobytes()+g.topk(10).indices.int().cpu().numpy().tobytes()
    f=t.ones((8,224,224,3),dtype=t.uint8)
    gallery(features(f),0);retrieve_one(f[:1])
    meta=dict(model=CHECKPOINT_SHA,device=t.cuda.get_device_name(),pad=err,alloc=t.cuda.max_memory_allocated(),torch=t.__version__,beta=beta,bc=bc)
    meta['denied']=restrict();print(json.dumps(meta),flush=True)
    for i in range(0,n,8):gallery(features(receive(8*PIXELS)),i)
    for j in range(N):
        sys.stdout.buffer.write(retrieve_one(receive(PIXELS),j==0));sys.stdout.buffer.flush()
if __name__=='__main__':main()




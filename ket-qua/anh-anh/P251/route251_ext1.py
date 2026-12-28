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
    perm=None
    d,p,dt,pa=a[0],a[1],a[2],a[5]
    avg=t.nn.functional.normalize(d+p+dt+pa,dim=1)
    axes=[]
    for u in [d+dt-p-pa,d+pa-dt-p,d+p-dt-pa]:
        for b in axes:u=u-(u*b).sum(1,True)*b
        assert u.norm(dim=1).min()>1e-5
        axes.append(t.nn.functional.normalize(u,dim=1))
    def remove(ax):
        return t.nn.functional.normalize(avg-sum((avg*b).sum(1,True)*b for b in ax),dim=1)
    sham=[b.roll(1,0) for b in axes];full=remove(axes);sh=remove(sham);main=remove(axes[:2])
    assert max(((d-pa)*full).sum(1).abs().max().item(),((dt-p)*full).sum(1).abs().max().item())<1e-5
    def probs(v,j):
        def score(z,ax):return (v@z.T)/(1-sum((v@b.T).square() for b in ax)).clamp_min(1e-7).sqrt()
        return (90*t.stack((v@a[j].T,score(full,axes),v@avg.T,score(sh,sham),v@full.T,score(main,axes[:2])))).softmax(-1)
    mean,std=[t.tensor(v,device='cuda')[:,None,None]for v in (CLIP_MEAN,CLIP_STD)]

    n,N=map(int,sys.argv[1:3]);beta,bc=map(int,sys.argv[3:])
    def features(x):
        x=x.cuda().permute(0,3,1,2).contiguous().float()/255
        return encode(m,(x-mean)/std,perm)
    raw=t.empty((n,512),device='cuda');base=t.empty((5,n,32875),device='cuda');host=t.empty((n,32875),device='cpu')
    def gallery(f,i):
        native,v=f;raw[i:i+8]=native[:n-i];parts=probs(v[:n-i],1);base[:,i:i+8]=parts[:5];host[i:i+8]=parts[5].cpu()
    def retrieve_one(x,check=False):
        if len(x)!=1:raise ValueError('single sketch only')
        q,h=features(x);weights=probs(h,0)
        out=t.cat([q@raw.T]+[u@v.T for u,v in zip(weights[:5],base)]+[t.cat([weights[5]@part.cuda().T for part in host.split(1024)],1)])
        return out.cpu().numpy().tobytes()
    f=t.ones((8,224,224,3),dtype=t.uint8)
    gallery(features(f),0);retrieve_one(f[:1])
    meta=dict(model=CHECKPOINT_SHA,device=t.cuda.get_device_name(),pad=err,alloc=t.cuda.max_memory_allocated(),torch=t.__version__,beta=beta,bc=bc)
    meta['denied']=restrict();print(json.dumps(meta),flush=True)
    for i in range(0,n,8):gallery(features(receive(8*PIXELS)),i)
    for j in range(N):
        sys.stdout.buffer.write(retrieve_one(receive(PIXELS),j==0));sys.stdout.buffer.flush()
if __name__=='__main__':main()




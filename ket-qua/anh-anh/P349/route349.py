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
    centered=a-a.mean(0)
    def retrieve_one(x,check=False):
        if len(x)!=1:raise ValueError('single sketch only')
        q,h,prob,diff=features(x)
        w=prob-1/49
        e=(beta*(diff@centered.T)).reshape(12,49,-1)
        dd=beta*(h@a.T)
        def aggregate(z):return w.reshape(1,-1)@z.flatten(0,1)
        def project(v):
            return v*((v*e).sum(1,True)/v.square().sum(1,True).clamp_min(1e-30))
        # Each head is predicted from the other eleven at corresponding sites.
        v=e.sum(0,keepdim=True)-e
        pred=project(v)
        S=aggregate(e); P=aggregate(pred); shifted=aggregate(project(v.roll(1,1)))
        scale=(pred.square().sum((0,1))/e.square().sum((0,1)).clamp_min(1e-30)).sqrt()
        weights=t.cat([dd,dd-S+P,dd-P,dd-S+shifted,dd-S+scale*S,dd-S]).softmax(-1)
        if check:
            assert e.mean(1).abs().max()<1e-4 and scale.max()<=1.00001
            assert ((pred*(e-pred)).sum(1).abs()/(1+e.square().sum(1))).max()<1e-5
            assert (weights.sum(1)-1).abs().amax()<1e-5
        out=t.cat([q@raw.T,weights@base.T])
        info=weights.topk(32).indices
        return out.cpu().numpy().tobytes()+info.int().cpu().numpy().tobytes()+weights[:3,info[0]].contiguous().cpu().numpy().tobytes()
    f=t.ones((8,224,224,3),dtype=t.uint8)
    gallery(features(f),0);retrieve_one(f[:1])
    meta=dict(model=CHECKPOINT_SHA,device=t.cuda.get_device_name(),pad=err,alloc=t.cuda.max_memory_allocated(),torch=t.__version__,beta=beta,bc=bc)
    meta['denied']=restrict();print(json.dumps(meta),flush=True)
    for i in range(0,n,8):gallery(features(receive(8*PIXELS)),i)
    for j in range(N):
        sys.stdout.buffer.write(retrieve_one(receive(PIXELS),j==0));sys.stdout.buffer.flush()
if __name__=='__main__':main()








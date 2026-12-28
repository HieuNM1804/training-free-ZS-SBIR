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

    n,N=map(int,sys.argv[1:3]);beta,bc=map(int,sys.argv[3:])
    def features(x):
        x=x.cuda().permute(0,3,1,2).contiguous().float()/255
        return encode(m,(x-mean)/std,perm)
    raw=t.empty((n,512),device='cuda');base=t.empty((n,32875),device='cuda')
    def gallery(f,i):
        native,v=f;raw[i:i+8]=native[:n-i];base[i:i+8]=(100*(v[:n-i]@a[1].T)).softmax(-1)
    def unit(c):return t.nn.functional.normalize(c-c.mean(0),dim=1)
    cq,cp=unit(a[0]),unit(a[1]);sham=cp[t.randperm(len(cp),generator=t.Generator().manual_seed(42))]
    def retrieve_one(x,check=False):
        if len(x)!=1:raise ValueError('single sketch only')
        q,h=features(x);g=h@a[0].T
        p=(100*g).softmax(-1);j=p.argmax(1,keepdim=True)
        def predict(c):
            m=(p@c)@c.T
            rest=p.scatter(1,j,0.);best=(rest@c)@c.T/rest.sum().clamp_min(1.e-25)
            loo=(m-p*c.square().sum(-1))/(1.-p).clamp_min(1.e-8)
            return loo.scatter(1,j,best.gather(1,j)),m
        pc,inc=predict(cp);qc,_=predict(cq);sc,_=predict(sham)
        u=t.cat([pc,inc,qc,sc]);u=(u-u.mean(-1,True))*g.std()/u.std(-1,keepdim=True).clamp_min(1e-9)
        out=t.cat([q@raw.T,(100*t.cat([g,u])).softmax(-1)@base.T])
        return out.cpu().numpy().tobytes()
    f=t.ones((8,224,224,3),dtype=t.uint8)
    gallery(features(f),0);retrieve_one(f[:1])
    meta=dict(model=CHECKPOINT_SHA,device=t.cuda.get_device_name(),pad=err,alloc=t.cuda.max_memory_allocated(),torch=t.__version__,beta=beta,bc=bc)
    meta['denied']=restrict();print(json.dumps(meta),flush=True)
    for i in range(0,n,8):gallery(features(receive(8*PIXELS)),i)
    for j in range(N):
        sys.stdout.buffer.write(retrieve_one(receive(PIXELS),j==0));sys.stdout.buffer.flush()
if __name__=='__main__':main()




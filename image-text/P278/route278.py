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
    def channel(B,diag):
        total=t.zeros(B.size(0),device=B.device);sq=t.zeros_like(total)
        for i in range(0,len(B),256):
            z=90*(a[0][i:i+256]@B.T)
            if not diag:z[:,i:i+len(z)].fill_diagonal_(-t.inf)
            v=z.softmax(-1);total+=v.sum(0);sq+=v.square().sum(0)
        return sq/total.square(),total
    H,mass=channel(a[1],False);selfH,_=channel(a[1],True);same,_=channel(a[0],False)
    sh=t.randperm(len(H),generator=t.Generator().manual_seed(42)).cuda()
    bank=t.stack([t.ones_like(H),H,H[sh],selfH,1/mass,same]);assert t.isfinite(bank).all() and (bank>0).all()
    def retrieve_one(x,check=False):
        if len(x)!=1:raise ValueError('single sketch only')
        q,h=features(x);g=(90*(h[0]@a[0].T)).softmax(-1)
        g=t.nn.functional.normalize(g*bank,p=1,dim=1)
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




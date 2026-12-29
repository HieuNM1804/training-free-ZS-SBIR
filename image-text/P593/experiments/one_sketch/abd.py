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
    for b in blocks[:11]:seq=b(seq)
    u=seq
    b=blocks[11]
    norm=b.ln_1(u)
    first=u+b.attention(norm)
    native=first+b.mlp(b.ln_2(first))
    def read(x):
        return F.normalize(v.ln_post(x)@v.proj,dim=-1)
    def final(x):
        return read(x+b.mlp(b.ln_2(x)))
    x=u[1:].transpose(0,1)
    z=norm[1:].transpose(0,1)
    att=b.attn
    wq,wk,wv=att.in_proj_weight.chunk(3)
    bq,_,bv=att.in_proj_bias.chunk(3)
    W=att.out_proj.weight
    n=len(z)
    init=v.ln_pre(v.class_embedding+v.positional_embedding[0])
    q0=F.linear(b.ln_1(init),wq,bq).reshape(12,64)
    bank=t.einsum('hc,hcw->hw',q0,wk.view(12,64,768))/8
    def route(x):
        return F.linear(x,bank).transpose(1,2)
    def values(x):
        return F.linear(x,wv).reshape(n,49,12,64).transpose(1,2)
    def pool(logit,table):
        return (logit.softmax(-1).unsqueeze(-2)@table).squeeze(-2).flatten(-2)
    def message(x):
        return F.normalize((center(F.linear(x,W))*v.ln_post.weight)@v.proj,dim=-1)
    def ar(x):
        return final(u[0]+F.linear(x+bv,W,att.out_proj.bias))
    q=F.linear(norm[0],wq,bq).reshape(n,12,64)
    key=F.linear(z,wk).reshape(n,49,12,64).transpose(1,2)
    natural=(q.unsqueeze(-2)@key.transpose(-1,-2)).squeeze(-2)/8
    base=route(z)
    table=values(z)
    w=base.softmax(-1)
    mass=w.mean(1)
    raw=table.transpose(1,2).flatten(2)
    weighted=(table*w[...,None]).transpose(1,2).flatten(2)
    def lin(x):return (center(F.linear(x,W))*v.ln_post.weight)@v.proj
    dirs=lin(weighted)
    amp=dirs.norm(dim=2)
    ids=t.cartesian_prod(t.arange(-3,4),t.arange(-3,4)).abs().sort(1).values
    swap=t.arange(49);gen=t.Generator().manual_seed(42)
    for v0 in ids.unique(dim=0):
        I=(ids==v0).all(1).nonzero().ravel();swap[I]=I[t.randperm(len(I),generator=gen)]
    x=pool(base,table)
    z=(weighted*(amp[:,swap.to(amp.device)]/amp.clamp_min(1e-12))[:,:,None]).sum(1)
    dot=lambda a,b:(a*b).sum(1,keepdim=True)
    F0=lin(x);T=z-x*dot(F0,lin(z))/dot(F0,F0).clamp_min(1e-12)
    T=T*F0.norm(dim=1,keepdim=True)/lin(T).norm(dim=1,keepdim=True).clamp_min(1e-12)
    parts=[x,.965925826289*x+.258819045103*T,.965925826289*x-.258819045103*T]
    V=t.stack([ar(y) for y in parts],1);U=t.stack([message(y) for y in parts],1)
    return t.cat([V,U],1),(U*U[:,:1]).sum(2)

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
        return t.cat((a.flatten(1),w),1).cpu().numpy().tobytes()
    for j in (1,32,N%32 or 1):process(t.ones((j,224,224,3),dtype=t.uint8))
    meta=dict(sha=CHECKPOINT_SHA,gpu=t.cuda.get_device_name(),torch=t.__version__,alloc=t.cuda.max_memory_allocated(),denied=restrict())
    print(json.dumps(meta),flush=True)
    for j in range(0,N,32):
        sys.stdout.buffer.write(process(receive(PIXELS*min(32,N-j))));sys.stdout.buffer.flush()
    for j in range(n):
        sys.stdout.buffer.write(process(receive(PIXELS)));sys.stdout.buffer.flush()
if __name__=='__main__':main()

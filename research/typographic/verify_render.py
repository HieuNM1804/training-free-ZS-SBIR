"""Independent blank reference and batch invariance checks on Kaggle."""
from pilot import *

@torch.inference_mode()
def verify_render():
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().float().eval();del ck
    m.requires_grad_(False)
    def digest():
        h=hashlib.sha256()
        for p in m.parameters():h.update(p.cpu().numpy().tobytes())
        return h.hexdigest()
    before=digest();words=json.loads((P/'words.json').read_text())
    t=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    blank=torch.ones(1,3,224,224,device='cuda')
    bz=normalize(m.encode_image(normalize_pixels(blank)),dim=-1)
    strips={};wordz={}
    for name,perm in (('real',False),('scrambled',True)):
        strips[name],_=panels(words,perm);strips[name]=strips[name].cuda()
        wordz[name]=torch.cat([normalize(m.encode_image(combine(blank.expand(len(s),-1,-1,-1),s[:,None])),dim=-1) for s in strips[name].split(64)])
    z=normalize(m.encode_image(combine(blank,strips['real'][:16][None])),dim=-1)
    null=z-bz-wordz['real'][:16]+bz
    error=float(null.abs().max());assert error<1e-5,error
    classes=json.loads((P/'sketchy/classes.json').read_text())['sketchy_1']
    paths,_,q=load('sketch',classes);dataset=Images(paths[:3])
    x=torch.stack([dataset[i] for i in range(3)]).cuda()
    ids=(100*q[:3].cuda()@t.T).softmax(-1).mean(1).topk(16,dim=1).indices
    a=measure(m,x,ids,t,strips,wordz,bz)
    order=[2,0,1];b=measure(m,x[order],ids[order],t,strips,wordz,bz)
    c=measure(m,x[1:2],ids[1:2],t,strips,wordz,bz)
    pe=max(float((a[k][order]-b[k]).abs().max()) for k in a)
    se=max(float((a[k][1:2]-c[k]).abs().max()) for k in a)
    assert max(pe,se)<1e-4,(pe,se)
    assert before==digest() and not torch.is_grad_enabled()
    assert all(not z.training for z in m.modules()) and all(p.grad is None and not p.requires_grad for p in m.parameters())
    return dict(blank_interaction_error=error,permutation_error=pe,singleton_error=se,parameter_sha256=before,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

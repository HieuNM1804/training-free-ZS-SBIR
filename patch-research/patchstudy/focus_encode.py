"""Record fixed and natural attention coverage from the same pass as the descriptors."""
from fill_choice_encode import Images,paths,data,load,visual
from direct_core import init,save,verified,t,np
from torch.nn import functional as fn
from pathlib import Path
import time,hashlib


def read(v,raw):
    layer=v.transformer.resblocks[11]
    seen=[]
    def capture(_,args,out):
        if out.ndim==3:seen.append(out)
    hook=layer.ln_1.register_forward_hook(capture)
    try:
        f,q=visual(v,t.cat([raw,raw.flip(2)]))[:2]
    finally:hook.remove()
    n=len(raw)
    assert len(seen)==1 and seen[0].shape==(50,2*n,768)
    norm=seen[0]
    z=norm[1:].transpose(0,1)
    wq,wk,_=layer.attn.in_proj_weight.chunk(3)
    bq=layer.attn.in_proj_bias.chunk(3)[0]
    start=layer.ln_1(v.ln_pre(v.class_embedding+v.positional_embedding[0]))
    q0=fn.linear(start,wq,bq).view(12,64)
    bank=t.einsum('hc,hcw->hw',q0,wk.view(12,64,768))/8
    fixed=fn.linear(z,bank).transpose(1,2)
    qc=fn.linear(norm[0],wq,bq).reshape(n*2,12,64)
    k=fn.linear(z,wk).reshape(n*2,49,12,64).transpose(1,2)
    natural=(qc.unsqueeze(-2)@k.transpose(-1,-2)).squeeze(-2)/8
    m=t.stack((fixed,natural),1).softmax(-1).double().mean(2)
    m=m/m.sum(-1,keepdim=True)
    M=1/m.square().sum(-1)
    gray=(raw.permute(0,3,1,2).contiguous().float()/255).mean(1,keepdim=True)
    e=fn.pad((gray[:,:,1:]-gray[:,:,:-1]).abs(),(0,0,0,1))+fn.pad(
             (gray[:,:,:,1:]-gray[:,:,:,:-1]).abs(),(0,1,0,0))
    e=fn.avg_pool2d(e,32).flatten(1).double()
    flat=e==0
    mass=e.sum(-1)
    prob=t.where(mass[:,None]>0,e/mass[:,None].clamp_min(1e-20),t.full_like(e,1/49))
    E=1/prob.square().sum(-1)
    fl=t.cat([flat,flat.reshape(n,7,7).flip(-1).flatten(1)])
    F=(fl[:,None]*m).sum(-1)
    inputs=t.stack([E,flat.sum(1),mass],1)
    values=t.stack([f,q],1).reshape(2,n,2,512).transpose(0,1)
    stats=t.stack([M,F],-1).reshape(2,n,2,2).transpose(0,1)
    return inputs,values,stats


@t.inference_mode()
def run(v,j):
    start=time.monotonic()
    files=paths('sketchy_'+j)[3]
    a,b,c='ce_tokens'+j+'.npy','p376_ce'+j+'.npz','mirror'+j+'.npy'
    ref={file:verified((file,tag)) for file,tag in [(a,'ce_tokens'),(b,'ce_language'),(c,'mirror_encode')]}
    base=np.stack([np.load(a,mmap_mode='r')[:,0],np.load(b)['q']],1)
    old=t.tensor(np.stack([base,np.load(c)],1),device='cuda')
    h=hashlib.sha256()
    measurements=[]
    n=0
    err=0.
    for raw in data.threaded_batches(Images(files),128,10,True):
        h.update(raw.numpy())
        x=raw.cuda(non_blocking=True)
        z,u,m=read(v,x)
        if n==0:
            alone=read(v,x[:1])
            single=[float((r[:1]-s).abs().max()) for r,s in zip((z,u,m),alone)]
            assert max(single)<2e-4
        err=max(err,float((u-old[n:n+len(raw)]).abs().max()))
        measurements.append((z,m))
        n+=len(raw)
        if n%4096==0:print(j,n,err)
    Z,M=[t.cat(a).cpu().numpy() for a in zip(*measurements)]
    assert n==len(files) and err<1e-4 and h.hexdigest() in Path('ce_tokens.log').read_text()
    file=Path('focus'+j+'.npz')
    assert not file.exists()
    np.savez(file,inputs=Z,focus=M)
    sha=hashlib.sha256(file.read_bytes()).hexdigest()
    print(j,sha,Z.mean(0),M.mean(0))
    save('focus_encode',j,dict(sha=sha,rgb=h.hexdigest(),measurements=Z.mean(0).tolist(),
        focus=M.mean(0).tolist(),n=n,err=err,alone=single,inputs=ref,seconds=time.monotonic()-start,
        workers=10,device=t.cuda.get_device_name()))


if __name__=='__main__':
    init()
    v=load()
    for j in '12':run(v,j)
    print('DONE')

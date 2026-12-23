"""Patch-specific finite changes through final FFN. One frozen image pass, no gradients."""
from pathlib import Path
from .radial import io,torch,np,freeze,normalize,metric,signed_root,radial
from torch.nn import functional as F

def center(x):return x-x.mean(-1,keepdim=True)

def redistribute(d,h,last,which):
    ln=last.ln_2;mlp=last.mlp;first=mlp[0];second=mlp[2]
    H=torch.stack([h,h+d.sum(1)],1);u=center(H)
    sd=(u.square().mean(2,keepdim=True)+ln.eps).sqrt();z=u/sd
    act=first(z*ln.weight+ln.bias);gate=(1.702*act).sigmoid();f=act*gate
    if which=='point':
        D=center(d)/sd[:,1:];c=gate[:,1:]
    else:
        m=z.sum(1,keepdim=True);D=center(d)
        extra=ln.eps*d.size(-1)*(1/sd).sum(1,keepdim=True).square()
        D=(D-((D@m.mT)/(m.square().sum(2,keepdim=True)+extra))*m)/sd.mean(1,keepdim=True)
        diff=act[:,1:]-act[:,:1]
        c=torch.where(diff==0,gate[:,1:],(f[:,1:]-f[:,:1])/diff)
    out=d+F.linear(F.linear(D*ln.weight,first.weight)*c,second.weight)
    Y=H+mlp(F.layer_norm(H,(H.size(-1),),ln.weight,ln.bias,ln.eps))
    return out,(out.sum(1)-(Y[:,1]-Y[:,0])).abs().amax()

def prefix(reader,paths):
    v=reader.visual;mean,sd=[torch.tensor(t,device='cuda')[:,None,None] for t in (io.CLIP_MEAN,io.CLIP_STD)]
    rows=[]
    for b in io.threaded_batches(io.Pixels(io.CACHE/'pixels',paths),64,2,True):
        x=b.cuda().permute(0,3,1,2).contiguous().float()/255
        z=v.conv1((x-mean)/sd).flatten(2).transpose(1,2)
        z=v.ln_pre(torch.cat((v.class_embedding.expand(len(z),1,-1),z),1)+v.positional_embedding).transpose(0,1)
        for block in reader.blocks[:-1]:z=block(z)
        rows.append(z[0].cpu())
    print('prefix',len(paths),flush=True);return torch.cat(rows)

def blocks(inputs,H,last,ij,scale,mode,errors):
    V,O,op,meta=inputs;op={k:x.double() for k,x in op.items()}
    bias=last.attn.out_proj(last.attn.in_proj_bias.chunk(3)[2]);assert len(H)==len(V)
    for l in range(0,len(V),64):
        sl=slice(l,l+64);v=V[sl].cuda().double();a=O['attention'][sl].cuda().double()
        x=(v*a[...,None]).transpose(1,2).flatten(2)
        if mode=='R':z=freeze.linear(x,op)
        else:
            d=F.linear(x,last.attn.out_proj.weight)
            curve,err=redistribute(d,H[sl].cuda().double()+bias,last,mode)
            errors.append(err)
            if mode=='secant' and l==0:assert err<1e-8,err
            z=(center(curve)*op['gain'])@op['proj']
        result=normalize(signed_root(radial(z)[:,ij[0],ij[1]])*scale).float()
        yield l,result

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3)
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    assert io.sha(ck)==io.visual.CHECKPOINT_SHA
    reader=io.visual.VisualReadouts(ck);assert not any(p.requires_grad for p in reader.visual.parameters())
    q,g=io.paths();sk=freeze.cached('sketch');ph=freeze.cached('photo')
    hq=prefix(reader,q);hg=prefix(reader,g);last=reader.blocks[-1].double()
    ij=torch.triu_indices(512,512,device='cuda');scale=(1+(ij[0]!=ij[1]).double()).sqrt()
    bank=torch.empty((len(g),len(scale)),dtype=torch.float32,device='cuda')
    rows=[];checks=[]
    for mode in ('R','point','secant'):
        errors=[]
        for l,x in blocks(ph,hg,last,ij,scale,mode,errors):bank[l:l+len(x)]=x
        print(mode,'gallery',l+len(x),flush=True)
        scores=torch.cat([(x@bank.T).cpu() for _,x in blocks(sk,hq,last,ij,scale,mode,errors)])
        err=torch.stack(errors).max().item() if errors else 0.;checks.append(err)
        assert scores.isfinite().all() and (mode!='secant' or err<1e-8),err
        rows.append(assess(scores,mode));print(mode,'error',err,flush=True)
    np.savez_compressed(io.OUT/'role_secant.npz',a=np.stack(rows),checks=checks,code=io.sha(__file__),gpu=torch.cuda.get_device_name(),ck=io.sha(ck),sk=sk[-1]['sha256'],ph=ph[-1]['sha256'])

def assess(scores,mode):
    _,g,s=io.labels();y=g[s];N=len(g);rows=[];idx=torch.arange(N);has=torch.bincount(s,minlength=N)>0
    for l in range(0,len(y),64):
        sl=slice(l,l+64);v=scores[sl];a=metric.evaluate.batched_metrics(v,y[sl],g,0,100)
        order=((v+1)*.5).clamp(min=torch.finfo(v.dtype).eps,max=1.).topk(N,1,sorted=True).indices
        rank=torch.empty_like(order).scatter_(1,order,idx.expand_as(order))
        own=rank.gather(1,s[sl,None].long())
        win=((rank>own)&has&(g==y[sl,None])).sum(1)/99
        rows.append(torch.cat([a,win[:,None]],1).double())
    a=torch.cat(rows);wt=1/torch.bincount(s)[s].double();w=torch.stack([torch.ones_like(wt),torch.ones_like(wt),wt],1)
    print(mode,a.mean(0),flush=True)
    def grouped(x):return x.new_zeros(25,3).index_add_(0,y.long(),x)
    return torch.stack([grouped(a*w),grouped(w)]).numpy()
if __name__=='__main__':run()

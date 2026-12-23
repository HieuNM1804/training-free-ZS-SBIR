"""Single-image key mass correction. The visual read and gallery stay fixed."""
from pathlib import Path
from torch.nn import functional as F
from . import radial as rr
from .radial import io,torch,np,extract,normalize,signed_root,freeze,metric

def multiplicities(pixels):
    assert pixels.dtype==np.uint8
    grid=pixels.reshape(-1,7,32,7,32,3).transpose(0,1,3,2,4,5)
    rows=np.ascontiguousarray(grid).view('V3').reshape(-1,49,1024).view('V3072').reshape(-1,49)
    mult=np.empty(rows.shape,dtype='uint8')
    for k,row in enumerate(rows):
        _,inv,cnt=np.unique(row,return_inverse=True,return_counts=True)
        mult[k]=cnt[inv]
    return mult

def encode(reader,bank,bias,x,record,ink,repeated):
    v=reader.visual
    h=v.conv1(x).flatten(2).transpose(1,2)
    z=v.ln_pre(torch.cat((v.class_embedding.expand(len(h),1,-1),h),1)+v.positional_embedding).transpose(0,1)
    for block in reader.blocks[:-1]:
        t=block.ln_1(z);att=block.attn
        if record is not None:
            # Diagnostic only, never used for the update.
            q,k,_=F.linear(t.transpose(0,1),att.in_proj_weight,att.in_proj_bias).reshape(len(x),50,3,12,64).permute(2,0,3,1,4)
            a=(q[:,:,1:]@k.mT)/8
            if bias is not None:a=a+bias[:,None,None,:]
            share=(a.softmax(-1)[:,:,:,1:]*repeated[:,None,None,:]).sum(-1).mean(1)
            record.append((share*ink).sum(1)/ink.sum(1).clamp_min(1))
        z=z+att(t,t,t,key_padding_mask=bias,need_weights=False)[0]
        z=z+block.mlp(block.ln_2(z))
    last=reader.blocks[-1];z=last.ln_1(z[1:]).transpose(0,1)
    A=F.linear(z,bank).transpose(1,2).softmax(-1)
    V=F.linear(z,last.attn.in_proj_weight[1536:]).view(len(z),49,12,64).transpose(1,2)
    return V,A

def pack(V,A,op,ij,scale):
    Z=freeze.linear((V.double()*A.double()[...,None]).transpose(1,2).flatten(2),op)
    T=rr.radial(Z)
    return normalize(signed_root(T[:,ij[0],ij[1]])*scale).float()

def evaluate(q,bank,y,g,s,sources):
    score=(q@bank.T).cpu()
    ap=metric.evaluate.batched_metrics(score,y,g,0,100)
    order=((score+1)*.5).clamp(min=torch.finfo(score.dtype).eps,max=1.).topk(len(g),1,sorted=True).indices
    rank=torch.empty_like(order).scatter_(1,order,torch.arange(len(g)).expand_as(order))
    own=rank.gather(1,s[:,None].long())
    mask=(g==y[:,None]) & sources
    return torch.cat([ap,(((rank>own)&mask).sum(1)/99)[:,None]],1)

@torch.inference_mode()
def run():
    io.setup();_,g,src=io.labels();y=g[src];sources=torch.bincount(src,minlength=len(g))>0
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    reader=io.visual.VisualReadouts(ck);filters=io.fixed.filters(reader)
    mu,sd=[torch.tensor(t,device='cuda')[:,None,None] for t in (io.CLIP_MEAN,io.CLIP_STD)]
    ij=torch.triu_indices(512,512,device='cuda');scale=(1+(ij[0]!=ij[1]).double()).sqrt()
    bank=torch.empty((len(g),len(scale)),device='cuda')
    for l,_,z,ph in extract('photo',ij,scale,'R'):bank[l:l+len(z)]=z
    vals,old,op,sm=freeze.cached('sketch');op={k:t.double() for k,t in op.items()}
    stats=[];scores=[];counts=[];err=0.
    for j,b in enumerate(io.threaded_batches(io.Pixels(io.CACHE/'pixels',io.paths()[0]),64,2,True)):
        k=64*j;sl=slice(k,k+len(b));x=(b.cuda().permute(0,3,1,2).contiguous().float()/255-mu)/sd
        m=multiplicities(b.numpy());counts.append(m)
        bias=F.pad(-torch.from_numpy(m).float().cuda().log(),(1,0));repeat=bias[:,1:]<0
        ink=b.cuda().reshape(len(b),7,32,7,32,3).amin((2,4,5)).reshape(len(b),49)<255
        col=[];att=[]
        for t in (None,bias):
            rec=[];v,a=encode(reader,filters,t,x,rec,ink,repeat)
            if t is None:err=max(err,(v.cpu()-vals[sl]).abs().max().item(),(a.cpu()-old['attention'][sl]).abs().max().item())
            q=pack(v,a,op,ij,scale)
            if j==0:
                v1,a1=encode(reader,filters,None if t is None else t[:1],x[:1],None,None,None)
                torch.testing.assert_close(q[:1],pack(v1,a1,op,ij,scale),rtol=1e-3,atol=1.e-4)
            col.append(evaluate(q,bank,y[sl],g,src[sl],sources));att.append(torch.stack(rec,1).cpu())
        stats.append(torch.stack(att,1));scores.append(torch.stack(col,1))
        if j%48==0:print(k,err,torch.cat(scores).mean(0),flush=True)
    a=torch.cat(scores);assert err<1e-5 and a.shape==(14179,2,3) and torch.isfinite(a).all()
    np.savez_compressed(io.OUT/'content_measure.npz',x=a.numpy(),att=torch.cat(stats).numpy(),m=np.concatenate(counts),s=src.numpy(),y=y.numpy(),photo=ph,sketch=sm['sha256'],err=err,code=io.sha(__file__),base=io.sha(rr.__file__),evaluator=io.sha(metric.evaluate.__file__),gpu=torch.cuda.get_device_name())
    print(a.mean(0),err,flush=True)
if __name__=='__main__':run()

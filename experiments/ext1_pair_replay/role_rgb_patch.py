"""Verify every tensor read by radial.extract directly against CLIP on audited RGB pixels."""
from pathlib import Path
from .radial import io,torch,np,freeze
from . import radial
from torch.nn import functional as F

@torch.inference_mode()
def run():
    io.setup();ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    rgb=io.OUT/'role_rgb_exact.npz';assert io.sha(ck)==np.load(rgb)['ck']
    reader=io.visual.VisualReadouts(ck);v=reader.visual;bank=io.fixed.filters(reader)
    last=reader.blocks[-1];att=last.attn;assert not any(p.requires_grad for p in v.parameters())
    mean,sd=[torch.tensor(t,device='cuda')[:,None,None] for t in (io.CLIP_MEAN,io.CLIP_STD)]
    rows=[]
    for kind,paths in zip(('sketch','photo'),io.paths(),strict=True):
        V,O,op,meta=freeze.cached(kind)
        for name,t in [('out',att.out_proj.weight),('gain',v.ln_post.weight),('proj',v.proj)]:assert torch.equal(op[name],t)
        n=0;err=torch.zeros(2,device='cuda')
        for b in io.threaded_batches(io.Pixels(io.CACHE/'pixels',paths),64,2,True):
            x=b.cuda().permute(0,3,1,2).contiguous().float()/255
            z=v.conv1((x-mean)/sd).flatten(2).transpose(1,2)
            z=v.ln_pre(torch.cat((v.class_embedding.expand(len(z),1,-1),z),1)+v.positional_embedding).transpose(0,1)
            for block in reader.blocks[:-1]:z=block(z)
            t=last.ln_1(z[1:]).transpose(0,1)
            a=F.linear(t,bank).transpose(1,2).softmax(-1)
            val=F.linear(t,att.in_proj_weight.chunk(3)[2]).view(len(t),49,12,64).transpose(1,2)
            sl=slice(n,n+len(t));n+=len(t)
            err=torch.maximum(err,torch.stack([(a-O['attention'][sl].cuda()).abs().max(),(val-V[sl].cuda()).abs().max()]))
            if n%4096==0 or n==len(paths):print(kind,n,err.tolist(),flush=True)
        assert n==len(paths)==len(V) and err.max()==0,err
        rows.append([n,*err.tolist()])
    np.savez_compressed(io.OUT/'role_rgb_patch.npz',x=np.array(rows),code=io.sha(__file__),ck=io.sha(ck),rgb=io.sha(rgb),radial=io.sha(radial.__file__),freeze=io.sha(freeze.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()

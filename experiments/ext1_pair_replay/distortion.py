"""Record geometry changes only. Do not change tokens or retrieval."""
import sys,json,torch,numpy as np
from pathlib import Path
from experiments.ext1_visual_error_audit import trajectory as tr, capture as io, audit

@torch.inference_mode()
def geometry():
    io.setup()
    files=io.paths()[1]
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    reader=io.visual.VisualReadouts(ck)
    v,bank=reader.visual,io.fixed.filters(reader)
    mu=torch.tensor(io.CLIP_MEAN,device='cuda')[:,None,None]
    sd=torch.tensor(io.CLIP_STD,device='cuda')[:,None,None]
    g,mg=tr.read('photo','patch')
    idx=torch.triu_indices(49,49,1,device='cuda')
    out=[]
    err=0.
    for j,b in enumerate(io.threaded_batches(io.Pixels(io.CACHE/'pixels',files),64,2,True)):
        x=b.cuda().permute(0,3,1,2).contiguous().float()/255
        y=v.conv1((x-mu)/sd).flatten(2).transpose(1,2)
        z=v.ln_pre(torch.cat((v.class_embedding.expand(len(y),1,-1),y),1)+v.positional_embedding).transpose(0,1)
        for layer in reader.blocks[:10]:
            z=layer(z)
        w=reader.blocks[10](z)
        for t,h in [(20,z),(22,w)]:
            f=io.fixed.read(reader,h[1:],bank).cpu()
            err=max(err,float((f-g[t,j*64:j*64+len(b)]).abs().max()))
        a,c=[h[1:].transpose(0,1) for h in (z,w)]
        def dist(h):
            return torch.cdist(h,h)[:,idx[0],idx[1]]
        da,dc=dist(a),dist(c)
        scale=dc.norm(dim=1)/da.norm(dim=1)
        shape=(dc/dc.norm(dim=1,keepdim=True)-da/da.norm(dim=1,keepdim=True)).norm(dim=1)
        displacement=(c-a).mean(1).norm(dim=1)/a.mean(1).norm(dim=1)
        out.append(torch.stack([shape,scale,displacement],1).cpu())
        if j%64==0: print(j,err,flush=True)
    assert err<1e-5 and len(torch.cat(out))==17100
    np.savez(io.OUT/'distortion.npz',values=torch.cat(out).numpy(),error=err,photo=mg['sha256'],code=io.sha(__file__))

if __name__=='__main__':geometry()

"""First-hit attention. Only sketch patches and original block 11 routing enter the solve."""
from experiments.ext1_visual_error_audit.mvp import score
import sys
from pathlib import Path

import torch
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze

def unit(x): return x/x.sum(-1,keepdim=True).clamp_min(1e-30)
def tv(a,b):return .5*(a-b).abs().sum(-1)

@torch.inference_mode()
def run(commit):
    io.setup();torch.set_num_threads(2);old,_=freeze.source('sketch');files=io.paths()[0]
    ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    reader=io.visual.VisualReadouts(ck);v,bank=reader.visual,io.fixed.filters(reader)
    mu,sd=[torch.tensor(k,device='cuda')[:,None,None] for k in (io.CLIP_MEAN,io.CLIP_STD)]
    rows=[];err=0.;vectors=[]
    for j,b in enumerate(io.threaded_batches(io.Pixels(io.CACHE/'pixels',files),64,2,True)):
        sl=slice(64*j,64*j+len(b));x=b.cuda().permute(0,3,1,2).contiguous().float()/255
        y=v.conv1((x-mu)/sd).flatten(2).transpose(1,2)
        z=v.ln_pre(torch.cat((v.class_embedding.expand(len(y),1,-1),y),1)+v.positional_embedding).transpose(0,1)
        for layer in reader.blocks[:10]:z=layer(z)
        layer=reader.blocks[10];att=layer.attn;h=layer.ln_1(z[1:]).transpose(0,1)
        q,k,_=torch.nn.functional.linear(h,att.in_proj_weight,att.in_proj_bias).reshape(len(b),49,3,12,64).permute(2,0,3,1,4)
        p=((q@k.transpose(-1,-2))/8).softmax(-1).mean(1).double()
        patches=layer(z)[1:];f=io.fixed.read(reader,patches,bank).cpu();err=max(err,float((f-old['visual'][sl]).abs().max()))
        flat=old['edge'][sl].cuda()==0
        a=old['attention'][sl].cuda().double()
        # Solve for the visits of each reader before the first hit on S.
        p=unit(p);keep=flat.all(1)|(~flat).all(1);u=flat&~keep[:,None]
        Q=p*u[:,None];R=p*(~u[:,None]);I=torch.eye(49,device=p.device)
        visits=torch.linalg.solve((I-Q).transpose(1,2).cpu(),(a*u[:,None]).transpose(1,2).cpu()).transpose(1,2).to(p.device)
        hit=a*(~u[:,None])+visits@R
        assert (hit>=0).all() and (hit*u[:,None]).abs().max()==0
        assert (hit.sum(2)-a.sum(2)).abs().max()<1e-10
        if j==0:
            H=torch.linalg.solve((I-Q).cpu(),R.cpu()).to(p.device)
            torch.testing.assert_close(hit,a*(~u[:,None])+(a*u[:,None])@H,rtol=0,atol=1e-10)
        t=reader.blocks[-1].ln_1(patches).transpose(0,1)
        desc=io.fixed.pool(reader,t,hit.float());vectors.append(desc)
        rows.append(torch.stack([tv(a,hit).mean(1),(desc*f.cuda()).sum(1)],1).cpu())
        if j%64==0:print(j,err,flush=True)
    assert err<1e-6 and all(not param.requires_grad for param in v.parameters())
    x=torch.cat(vectors);g=freeze.source('photo')[0]['visual'].cuda()
    score.run('firsthit',commit,[__file__,io.fixed.__file__],lambda sl:x[sl]@g.T,{'diag':torch.cat(rows).numpy()},[{'branch':'research/sketch-first-hit','error':err}])
if __name__=='__main__':run(sys.argv[1])


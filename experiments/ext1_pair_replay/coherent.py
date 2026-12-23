"""Compare weight-only responses to a shared and an independent head perturbation."""
from pathlib import Path
import numpy as np,torch
from .head_pairs import io,freeze

def operators(reader,op):
    a=reader.blocks[-1];I=torch.eye(768,device='cuda',dtype=torch.double)
    left=((I-I.mean(0))*a.ln_1.weight.double())@a.attn.in_proj_weight[1536:].double().T
    right=freeze.linear(I,op)
    B=left.view(768,12,64).transpose(0,1)@right.view(12,64,512)
    T=B.sum(0);C=T.T@T;N=(B.mT@B).sum(0)
    R=torch.linalg.inv(torch.linalg.cholesky(N.cpu()))
    e,U=torch.linalg.eigh(R@C.cpu()@R.T);W=R.T@U
    err=max(float((T-left@right).abs().max()),float((W.T@N.cpu()@W-I[:512,:512].cpu()).abs().max()),float((W.T@C.cpu()@W-e.diag()).abs().max()))
    assert err<1e-7 and e.min()>0 and e.max()<=12
    return W.cuda(),e.cuda(),err

@torch.inference_mode()
def run():
    io.setup();ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    reader=io.visual.VisualReadouts(ck);v,old,op,log=freeze.cached('sketch');op={k:t.double() for k,t in op.items()}
    W,e,err=operators(reader,op);rows=[]
    for start in range(0,len(v),128):
        sl=slice(start,start+128);a=v[sl].cuda().double();f=freeze.pool(a,old['attention'][sl].cuda().double(),op)
        z=torch.stack([f,freeze.linear(a.mean(2).flatten(1),op)])/f.norm(dim=-1,keepdim=True)
        err=max(err,float((z[0]-old['visual'][sl].cuda()).abs().max()));rows.append(z@W)
    x=torch.cat(rows,1);_,gl,src=io.labels();ids,j=src.unique(return_inverse=True);c=gl[ids].cuda();j=j.cuda()
    a=x.new_zeros(2,len(c),512);a.index_add_(1,j,x/j.bincount()[j,None]);h=torch.stack([a[:,c==k].mean(1) for k in range(25)],1)
    d=(100*h[:,c]-a)/99;s=(h.sum(1,True)-h[:,c]+d)/25
    b=torch.stack([s,d-s,a-d],2).square();t=(b@e)/b.sum(-1)
    print(err,e.min(),e.max(),t.mean(1));assert err<1e-5 and t.isfinite().all()
    np.savez_compressed(io.OUT/'coherent.npz',x=t.cpu(),e=e.cpu(),y=c.cpu(),err=err,code=io.sha(__file__),ref=log['sha256'],gpu=torch.cuda.get_device_name(),weights=io.visual.CHECKPOINT_SHA)
if __name__=='__main__':run()

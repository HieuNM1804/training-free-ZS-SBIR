"""Weight-only upper limit on the variance transferred from a shared token shift."""
from pathlib import Path
import torch,numpy as np
from torch.nn.functional import normalize
from .head_pairs import io,freeze
from . import coherent
from experiments.ext1_visual_error_audit.mvp import score

def cap(W,e):
    h=e.clamp_min(1).rsqrt();T=(W*h)@torch.linalg.inv(W.cpu()).cuda()
    assert (e*h.square()).max()<1+1e-10
    return T,float((T@W-W*h).abs().max())

def diagnostics(X,g,gl,src):
    # Called after retrieval only. No class or population estimate enters the descriptors.
    ids,j=src.unique(return_inverse=True);c=gl[ids].cuda();j=j.cuda()
    a=X.new_zeros(2,len(c),512);a.index_add_(1,j,X/j.bincount()[j,None]);h=torch.stack([a[:,c==k].mean(1) for k in range(25)],1)
    H=g.double()-g.double().mean(0);P=(H.T@H)/len(g)
    def energy(z):return ((z@P)*z).sum(-1)
    return torch.stack([energy(h.mean(1)),energy(h-h.mean(1,True)).mean(1),energy(a-h[:,c]).mean(1)],1)

@torch.inference_mode()
def run():
    io.setup();ck=next(Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    reader=io.visual.VisualReadouts(ck);op={k:t.double() for k,t in freeze.cached('sketch')[2].items()}
    W,e,err=coherent.operators(reader,op);T,r=cap(W,e)
    f=freeze.source('sketch')[0]['visual'].cuda();g=freeze.source('photo')[0]['visual'].cuda()
    q=normalize(f.double()@T).float();r=max(r,float((q[:1]-normalize(f[:1].double()@T).float()).abs().max()))
    assert r<1e-6 and err<1e-7 and q.isfinite().all() and not q.requires_grad
    _,gl,src=io.labels();y=gl[src];out=[]
    for l in range(0,len(q),64):
        sl=slice(l,l+64);out.append(score.evaluate.batched_metrics((q[sl]@g.T).cpu(),y[sl],gl,0,100))
    ap=torch.cat(out).numpy();print('AP',ap.mean(0,dtype=float),flush=True)
    E=diagnostics(torch.stack([f,q]).double(),g,gl,src);print(E,E[:,0]/E[:,1],flush=True)
    np.savez_compressed(io.OUT/'cap_gain.npz',ap=ap,y=y.numpy(),energy=E.cpu().numpy(),err=max(r,err),code=io.sha(__file__),parent=io.sha(coherent.__file__),evaluator=io.sha(score.evaluate.__file__),weights=io.visual.CHECKPOINT_SHA,gpu=torch.cuda.get_device_name(),modes=int((e>1).sum()))
if __name__=='__main__':run()

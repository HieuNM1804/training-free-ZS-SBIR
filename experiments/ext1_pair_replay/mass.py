"""Second moment of the message conditional on a sampled location."""
import torch,numpy as np
from torch.nn.functional import normalize
from .head_pairs import io,freeze
from .avnull import score
from .ref_bilinear import signed_root
from experiments.ext1_visual_error_audit.mvp import score as metric

def conditional(Z,b):
    # A location with zero mass has zero message. Keep it at zero.
    Y=Z/torch.where(b>0,b,1.).sqrt().unsqueeze(-1)
    return Y.mT@Y

@torch.inference_mode()
def run():
    io.setup();v,o,op,meta=freeze.cached('sketch');op={k:t.double() for k,t in op.items()}
    p=normalize(signed_root(freeze.source('photo')[0]['visual'].cuda()));_,gl,s=io.labels();y=gl[s];rows=[];conc=[];errs=[]
    for k in range(0,len(v),64):
        sl=slice(k,k+64);V=v[sl].cuda().double();A=o['attention'][sl].cuda().double();b=A.mean(1)
        Z=freeze.linear((V*A[...,None]).transpose(1,2).flatten(2),op);U=freeze.linear(V.transpose(1,2).flatten(2),op)
        errs.append(float((normalize(Z.sum(1))-o['visual'][sl].cuda()).abs().max()))
        C=conditional(Z,b);conc.append(b.square().sum(1).cpu())
        if k==0:
            assert (b.sum(1)-1).abs().max()<1e-6
            Z1=torch.cat((.25*Z,.75*Z),1);b1=torch.cat((.25*b,.75*b),1)
            torch.testing.assert_close(C,conditional(Z1,b1),atol=1e-11,rtol=1e-11)
            torch.testing.assert_close(C[:1],conditional(Z[:1],b[:1]),atol=1e-11,rtol=1e-11)
        out=[]
        for X in (C,U.mT@U):
            a=score(X,p).cpu();out.append(metric.evaluate.batched_metrics(a,y[sl],gl,0,100))
        rows.append(torch.stack(out,1))
        if k%4096==0:print(k,max(errs),flush=True)
    ap=torch.cat(rows).numpy();print('AP',ap.mean(0,dtype=float),flush=True);assert max(errs)<2e-6
    np.savez_compressed(io.OUT/'mass.npz',ap=ap,y=y.numpy(),concentration=torch.cat(conc).numpy(),err=max(errs),code=io.sha(__file__),cache=meta['sha256'],evaluator=io.sha(metric.evaluate.__file__),weights=io.visual.CHECKPOINT_SHA,gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()

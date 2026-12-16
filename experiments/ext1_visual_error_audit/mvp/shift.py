"""Fixed response to a common pre-value token displacement. Visual weights only."""
from pathlib import Path
import sys
import torch
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io, weight_diagnostic
from experiments.ext1_visual_error_audit.mvp import freeze, score


def check(reader, M):
    # Algebraic control on artificial inputs, no transformation of real images.
    layer = reader.blocks[-1]
    v = reader.visual
    a = layer.attn
    bank = io.fixed.filters(reader).double()
    V = a.in_proj_weight.chunk(3)[2].double()
    op = {"out":a.out_proj.weight.double(),"gain":v.ln_post.weight.double(),"proj":v.proj.double()}
    def read(x):
        p = F.linear(x,bank).transpose(1,2).softmax(-1)
        val = F.linear(x,V).reshape(len(x),49,12,64).transpose(1,2)
        return freeze.pool(val,p,op), p
    t = torch.randn(9,49,768,dtype=torch.double,device="cuda")
    b = torch.randn(9,1,768,dtype=torch.double,device="cuda")
    old, a = read(t)
    new, w = read(t+b)
    torch.testing.assert_close(a,w,rtol=0,atol=1e-12)
    error = float(((new-old)-b[:,0]@M).abs().max())
    assert error < 1e-10
    return error


@torch.inference_mode()
def main(commit):
    io.setup()
    M = weight_diagnostic.transfer()
    ck = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    err = check(io.visual.VisualReadouts(ck), M)
    C = M.T@M
    ev,U = torch.linalg.eigh(C)
    rho = ev.mean()
    T = (U * (ev+rho).rsqrt()) @ U.T
    eye = torch.eye(512,dtype=C.dtype,device=C.device)
    torch.testing.assert_close(T@(C+rho*eye)@T,eye,rtol=0,atol=1e-10)
    print("response error and ridge",err,float(rho),flush=True)
    # The persisted original descriptors differ from unnormalized z only by
    # a positive scalar per sample, canceled by final unit normalization.
    def encode(role):
        old, _ = freeze.source(role)
        z = old["visual"].cuda()
        y = F.normalize(z.double()@T,dim=-1).float()
        assert y.shape==z.shape and y.isfinite().all()
        return y
    q, g = encode("sketch"), encode("photo")
    score.run("shift",commit,[__file__,weight_diagnostic.__file__],lambda sl:q[sl]@g.T,
              {"eigenvalues":ev.cpu().numpy(),"rho":float(rho),"identity_error":err},[])


if __name__=="__main__":
    main(sys.argv[1])

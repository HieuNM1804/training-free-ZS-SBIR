"""Photo-only removal of the within-image covariance direction, with no references."""
import sys
import torch
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import score, freeze


def apply(v, a, g, op, base):
    # Form the direction from one image at a time. Scaling g by a common
    # factor (patch sums versus patch means) has no effect on this projector.
    weights = a.double()
    g = g[:, None, :].double()
    centered = g - (weights * g).sum(-1,keepdim=True) / weights.sum(-1,keepdim=True)
    d = freeze.pool(v, (weights*centered).float(), op).double()
    z = base.double()
    norm2 = (d*d).sum(1,keepdim=True)
    denom = torch.where(norm2 > 0, norm2, 1.)
    component = d * ((d*z).sum(1,keepdim=True) / denom)
    residual = z - component
    valid = (norm2 > 0) & (residual.norm(dim=1,keepdim=True)>0)
    desc = torch.where(valid, residual, z)
    orthogonal = torch.nn.functional.cosine_similarity(desc, d, dim=1)
    assert orthogonal[valid[:,0]].abs().max() < 1e-8
    diag = torch.cat((component.norm(dim=1,keepdim=True)/z.norm(dim=1,keepdim=True),
                      valid.double(), orthogonal.abs()[:,None]),1)
    return desc.float(), diag


@torch.inference_mode()
def main(commit):
    io.setup()
    run, diag, log = score.encode("photo", apply)
    print("fraction of norm removed, valid, absolute cosine", diag.mean(0), flush=True)
    score.run("detail", commit, [__file__], run, {"projection": diag}, [log])


if __name__ == "__main__":
    main(sys.argv[1])

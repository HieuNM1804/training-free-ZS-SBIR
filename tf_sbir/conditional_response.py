"""Remove only the visual score component explained by B1 in an isometric anchor frame."""

import torch
from torch.nn import functional as F


class ResponseFrame:
    def __init__(self, photo, patch, anchor_text):
        # All sums include every original seen-photo record, including equal pixel files.
        work=patch.double().cpu()
        mu=work.mean(0,keepdim=True)
        work-=mu
        cov=work.T@work/len(work)
        values,axes=torch.linalg.eigh(cov)
        assert values.min()>values.max()*1e-12
        ridge=values.mean()
        whiten=(axes*(values+ridge).rsqrt())@axes.T
        # The columns of the polar factor are orthonormal, so dot products are
        # identical before and after expansion from 512 dimensions to photo indices.
        polar=(work@axes)*(values*len(work)).rsqrt()
        polar=polar@axes.T
        self.isometry_error=float((polar.T@polar-torch.eye(len(values))).abs().max())
        assert self.isometry_error<1e-8
        self.mu=mu.to(patch)
        self.white=whiten.to(patch)
        self.frame=polar.to(patch)
        self.images=(photo-photo.mean(0)).T.contiguous()
        self.texts=(anchor_text-anchor_text.mean(0)).T.contiguous()

    def read(self, patch, key, side):
        white=F.normalize((patch-self.mu)@self.white,dim=1)
        a=white@self.frame.T
        b=F.normalize(key@(self.images if side=="sketch" else self.texts),dim=1)
        rho=(a*b).sum(1,keepdim=True).clamp(-1,1)
        residual=a-rho*b
        length=residual.norm(dim=1,keepdim=True)
        assert length.min()>1e-6 and (residual*b).sum(1).abs().max()<3e-6
        # The synthetic direction has the same angle to a for every single image.
        wrong=b.roll(971,1)
        tangent=F.normalize(wrong-(wrong*a).sum(1,keepdim=True)*a,dim=1)
        null=length*a-rho*tangent
        assert (null.norm(dim=1)-1).abs().max()<4e-5
        assert ((null*a).sum(1,keepdim=True)-length).abs().max()<4e-5
        return {"white":white,"raw":a,"perp":residual/length,"energy":residual,"null":null,
                "rho":rho[:,0],"fraction":length[:,0].square()}


def scores(q,g,t,u):
    b=t@u.T
    old=q["white"]@g["white"].T
    relative=q["raw"]@g["raw"].T
    assert (old-relative).abs().max()<5e-6
    innovations={k:q[k]@g[k].T for k in ("perp","null","energy")}
    innovations["query"]=q["perp"]@g["raw"].T
    innovations["gallery"]=q["raw"]@g["perp"].T
    out={"baseline1":b,"white_only":old,"unchanged":.75*b+.25*old,
         "no_projection":.75*b+.25*relative}
    for k,v in innovations.items():
        out[k+"/image"]=v
        out[k+"/b1"]=.75*b+.25*v
    return out

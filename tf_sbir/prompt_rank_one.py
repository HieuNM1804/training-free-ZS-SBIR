"""Is a change invisible to softmax influential through estimation of B1's domain subspace?"""

from types import SimpleNamespace

import torch
from torch.nn import functional as F


KEYS = ("original","specific","swap_axes","hold_axes","center_original","center_specific",
        "swap_mean","swap_residual")


def space(d):
    return torch.linalg.svd(d,full_matrices=False).Vh[:4].T.contiguous()


def split(pair):
    z = pair[0]-pair[1]
    mean = z.mean(0)
    return mean,z-mean


def factorizations(pre,post):
    a,b = [split(x) for x in (pre,post)]
    axes = [space(x) for x in (a[0]+a[1],b[0]+b[1],a[1],b[1],b[0]+a[1],a[0]+b[1])]
    return [(pre,axes[0]),(post,axes[1]),(pre,axes[1]),(post,axes[0]),(pre,axes[2]),
            (post,axes[3]),(pre,axes[4]),(pre,axes[5])]


def controls(pairs):
    axes = torch.stack([q for _,q in pairs])
    proj = axes@axes.transpose(1,2)
    overlap = torch.einsum("iab,jba->ij",proj,proj)
    angles = torch.linalg.svdvals(axes[:1].transpose(1,2)@axes)
    centers,raw,parts = [],[],[]
    for x,q in pairs[:2]:
        u,v = split(x)
        n = len(v)
        d = x[0]-x[1]
        torch.testing.assert_close(d.T@d,v.T@v+n*torch.outer(u,u),atol=1e-10,rtol=1e-10)
        centers.append(u)
        raw.append(torch.linalg.svdvals(d)[:6])
        parts.append(torch.stack((n*u.square().sum(),v.square().sum(),d.square().sum())))
    centers = torch.stack(centers)
    fraction = (centers@axes).square().sum(2)/centers.square().sum(1)
    return dict(overlap=overlap,cosines=angles,mean_coverage=fraction,raw_singular=torch.stack(raw),
                powers=torch.stack(parts))


def rebuild(spec,output_model,device):
    xy,proj = spec
    x = xy[0]
    x = F.normalize(x-(x@proj)@proj.T,dim=1)
    top = torch.linalg.svd(x,full_matrices=False).Vh[:1].T.contiguous()
    x = F.normalize(x-(x@top)@top.T,dim=1)
    _,s,v = torch.linalg.svd(x,full_matrices=False)
    v = v.T.contiguous()
    spectrum = s.square()/len(x)
    scale = (spectrum+.1*spectrum.max()).pow(-.125)
    fields = dict(domain=proj,common=top,input_basis=v,input_scale=scale,atoms=F.normalize((x@v)*scale,dim=1))
    return SimpleNamespace(**{k:z.to(device) for k,z in fields.items()},target=output_model.target,
                         output_basis=output_model.output_basis,output_scale=output_model.output_scale,
                         output_atoms=output_model.output_atoms)

"""Three-coordinate moments under a random spatial word direction, including a nonzero origin."""

import torch
from torch.nn import functional as F

from tf_sbir import contrast_direction_law as integration, word_switch_plane as plane


KEYS = ("dictionary", "center", "spherical", "covariance", "displaced", "shifted", "mean_axis")


def features(u0, u1, delta):
    u0, u1, delta = u0.double(), u1.double(), delta.double()
    mass = F.normalize(delta.norm(dim=2), dim=1, p=1)
    e = delta-mass[:,:,None]*delta.sum(1,keepdim=True)
    frame = plane.basis(u0,u1)
    response = e@frame.transpose(1,2)
    outside = e-response@frame
    raw = torch.cat((mass[:,:,None],response),2)
    b,r = torch.linalg.qr(raw-raw.mean(1,keepdim=True),mode="reduced")
    assert r.diagonal(dim1=1,dim2=2).abs().min()>1e-10
    return b,b.transpose(1,2)@outside


def gaussian_second(cov, shift, order=64):
    """E[zz^T/(z^Tz)], z Gaussian with covariance cov and mean shift."""
    unit = (cov.diagonal(dim1=1,dim2=2).sum(1)+shift.square().sum(1)).clamp_min(1e-40)
    eig, v = torch.linalg.eigh(cov/unit[:,None,None])
    eig = eig.clamp_min(0)
    d = (v.transpose(1,2)@shift.unsqueeze(-1)).squeeze(-1)/unit.sqrt()[:,None]
    x, weight = integration.nodes(order, eig.device)
    denom = 1+eig[:,None]*x
    reduced = d[:,None]/denom
    exponent = denom.log().sum(2)+(d[:,None]*reduced).sum(2)*x[:,0]
    mass = weight[:,0]*(-.5*exponent).exp()
    corrected = torch.diag_embed((mass[:,:,None]*(eig[:,None]/denom)).sum(1))
    corrected = corrected+reduced.transpose(1,2)@(mass[:,:,None]*reduced)
    return v@corrected@v.transpose(1,2)


def second(directions):
    x = F.normalize(directions,dim=1,eps=1e-40)
    return (x@x.transpose(1,2))/x.shape[-1]


def analyze(u0,u1,delta,words):
    basis,f = features(u0,u1,delta)
    t = words.double()
    prior = (100*(u0.double()@t.T)).softmax(1)
    centered = t-t.mean(0)
    projections = f@centered.T
    offset = -(projections@prior.unsqueeze(-1))[:,:,0]
    # Center first to avoid losing precision at a high-confidence pivot.
    raw = t[None]-t[prior.argmax(1)][:,None]
    contrasts = F.normalize(raw-prior[:,None]@raw,dim=2,eps=1e-100)
    empirical = f@contrasts.transpose(1,2)
    covariance = (projections@projections.transpose(1,2))/len(t)
    spherical = (f@f.transpose(1,2))*(centered.square().sum()/centered.numel())
    result = dict(dictionary=second(empirical),center=second(projections),
                  mean_axis=second(offset[:,:,None]))
    zero = torch.zeros_like(offset)
    error = []
    for k,cov,shift in (("spherical",spherical,zero),("covariance",covariance,zero),
                        ("displaced",spherical,offset),("shifted",covariance,offset)):
        result[k] = gaussian_second(cov,shift)
        check = gaussian_second(cov,shift,128)
        error.append((result[k]-check).abs().max())
    matrices = torch.stack([result[k] for k in KEYS],dim=1)
    error.append((matrices.diagonal(dim1=-2,dim2=-1).sum(2)-1).abs().max())
    return basis, matrices, torch.stack(error)

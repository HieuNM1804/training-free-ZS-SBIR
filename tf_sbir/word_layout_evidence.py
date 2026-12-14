"""Does the spatial variation of an individual CLIP noun agree with the object's relation map?"""

import torch
from torch.nn import functional as F


def alignment(fields, references, grid):
    """Compute the cosine of projected pairwise distances for every word and image.

    fields has shape B x W x L, references has shape B x R x (L choose 2).
    Centering each field and dropping additive endpoint terms leave the
    projected squared distances unchanged. Uninformative constant fields score zero.
    """
    z = fields-fields.mean(2, keepdim=True)
    z = F.normalize(z, dim=2)
    edges = -2*z[:, :, grid.left]*z[:, :, grid.right]
    axes = torch.cat((grid.site, grid.partial),1).to(fields)
    removed = edges @ axes
    residual = edges - removed @ axes.T
    return F.normalize(residual, dim=2, eps=1e-7) @ references.transpose(1,2)


def read(parts, words):
    # Remove a common prompt direction. The remaining logits differ from
    # centered local lexical logits by a location-independent shift and scale.
    return ((words-words.mean(0, keepdim=True)) @ F.normalize(parts,dim=2).transpose(1,2))


def conditional(prior, evidence):
    # An isotropic unit-variance likelihood on unit directions has log p = cos + const.
    return F.normalize(prior*evidence.exp(),p=1,dim=1)

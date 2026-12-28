"""Controls for cross-depth spatial correspondence. Pixels and the CLIP path are unchanged."""

import torch
from torch.nn import functional as F

from tf_sbir.relation_origin import gram, unit, edge_code, scalar_code


def codes(seq, grid):
    g = gram(seq)
    diag = g.diagonal(dim1=1,dim2=2)
    raw = -2*g[:,grid.left,grid.right]
    distances = raw+diag[:,grid.left]+diag[:,grid.right]
    site = raw-(raw@grid.site)@grid.site.T
    rotated = site-(site@grid.scrambled)@grid.scrambled.T
    # Permute only the assignment of patch identities to grid coordinates.
    # The attention computation and all pixels remain the originals.
    wrong = g[:,grid.order][:,:,grid.order]
    return dict(joint=unit(edge_code(g,grid)), cka=unit(g.flatten(1)), distance=unit(distances),
                site=unit(site), null=unit(rotated), unpaired=unit(edge_code(wrong,grid)))


def input_maps(rgb, embedded, visual, grid):
    side = visual.conv1.stride[0]
    patches = F.unfold(rgb, kernel_size=side, stride=side).transpose(1,2)
    pixels = patches.reshape(len(rgb),-1,3,side*side).double()
    means = pixels.mean(3,keepdim=True)
    variance = (pixels-means).square().mean((2,3))
    # Variance sums within-channel fluctuations, with no grayscale conversion.
    means = means.squeeze(3)
    translated = means-means.mean(1,keepdim=True)
    no_pos = visual.ln_pre(embedded)
    axes = (embedded+visual.positional_embedding[1:]).double()
    return dict(rgb_mean=unit(edge_code(translated@translated.transpose(1,2),grid)),
                rgb_variance=scalar_code(variance,grid), rgb_std=scalar_code(variance.sqrt(),grid),
                conv=unit(edge_code(gram(embedded),grid)),raw=unit(edge_code(gram(axes),grid)),
                isotropic=unit(edge_code(gram(F.normalize(axes-axes.mean(2,keepdim=True),dim=2)),grid)),
                no_position=unit(edge_code(gram(no_pos),grid)))


def encode(reader,rgb,grid,mean,std):
    v=reader.visual
    embedded = v.conv1((rgb-mean)/std).flatten(2).transpose(1,2)
    start = v.ln_pre(torch.cat([v.class_embedding.expand(len(rgb),1,-1),embedded],1)+v.positional_embedding)
    seq = start.transpose(0,1)
    for block in reader.blocks[:8]:
        seq = block(seq)
    out = {f"early_{k}":z for k,z in codes(start[:,1:],grid).items()}
    out.update({f"deep_{k}":z for k,z in codes(seq[1:].transpose(0,1),grid).items()})
    out.update(input_maps(rgb,embedded,v,grid))
    return out

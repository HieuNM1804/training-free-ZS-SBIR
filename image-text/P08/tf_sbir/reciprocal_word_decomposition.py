"""Decompose the reciprocal gap on exactly the same source-balanced pairs."""

import torch


FIELDS = ("forward", "reverse", "assign", "row_gap", "column_gap", "mean_square", "common_square",
          "sketch_square", "product", "lead", "lost", "neutral_tie")
KEYS = ("w","collision","relative","photo","ccenter","b1","geometry","own","replicate")


def credit(x):
    return (x>0).double()+.5*(x==0).double()


def measure(z, rows, source, same, different):
    # One score per sketch and source photo. Duplicate drawings share only the physical column.
    all_rows = torch.arange(len(source),device=z.device)
    own = z[rows,source[rows]][:,None]
    other = z[all_rows,source][None]
    ij = z[rows][:,source]
    ji = z[:,source[rows]].T
    forward = own-ij
    reverse = own-ji
    true = (forward+(other-ji))*.5
    # Difference of a photo column preference and a sketch row preference.
    photo = (forward-(other-ji))*.5
    sketch = (reverse-(other-ij))*.5
    assert (reverse-true-sketch).abs().max()<1e-9
    f,r = credit(forward),credit(reverse)
    gain = (r-f).clamp_min(0)
    loss = (f-r).clamp_min(0)
    fields = (f,r,credit(true),forward,reverse,true.square(),photo.square(),sketch.square(),photo*sketch,
              gain,loss,(true==0).double())
    return torch.stack([torch.stack([(v*w).sum(1) for v in fields],1) for w in (same,different)],1)


def opponent(rows,labels,source,counts):
    equal = labels[rows,None]==labels[None]
    distinct = source[rows,None]!=source[None]
    panels = []
    for test in (equal&distinct,~equal):
        w = test/counts.double()[None]
        panels.append(w/w.sum(1,keepdim=True))
    return panels


def centered(y,c):
    # Control on a fixed CLIP vocabulary only. Used for diagnosis.
    cy = y.square().sum(1)
    return c-cy[None]

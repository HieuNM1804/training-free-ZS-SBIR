"""Discover one object region per image using a within-image normalized cut."""

from pathlib import Path

import numpy as np
from scipy import ndimage
import torch
from torch.nn import functional as F


def boxes_and_masks(patches, magnitudes):
    z=F.normalize(patches.float(),dim=-1)
    affinity=z@z.transpose(1,2)
    # TokenCut's published 0.2 threshold and epsilon; the nodes here are frozen CLIP contributions.
    graph=torch.where(affinity>.2,1.,1.e-5).double()
    degrees=graph.sum(2)
    inv=degrees.rsqrt()
    eig,vec=torch.linalg.eigh(inv[:,:,None]*graph*inv[:,None,:])
    unique=(eig[:,-2]-eig[:,-3]) > 49*torch.finfo(eig.dtype).eps
    vector=inv*vec[:,:,-2]
    sides=vector>vector.mean(1,keepdim=True)
    m=magnitudes.double()
    high=(sides*m).sum(1)/sides.sum(1).clamp_min(1)
    low=((~sides)*m).sum(1)/(~sides).sum(1).clamp_min(1)
    chosen=torch.where((high>=low)[:,None],sides,~sides).numpy()
    chosen[~unique.numpy()]=True
    mass=m.numpy()
    boxes=[]
    masks=[]
    for mask,weight in zip(chosen,mass,strict=True):
        labels,count=ndimage.label(mask.reshape(7,7))
        if count:
            support=np.bincount(labels.ravel(),weights=weight,minlength=count+1)
            component=labels==(1+np.argmax(support[1:]))
        else:
            component=np.ones((7,7),dtype=bool)
        y,x=np.where(component)
        boxes.append((x.min(),y.min(),x.max()+1,y.max()+1))
        masks.append(component.ravel())
    return torch.tensor(np.array(boxes),dtype=torch.int16),torch.from_numpy(np.stack(masks))


def pixel_box(box,size,center=False):
    width,height=size
    x0,y0,x1,y1=map(int,box)
    x0,x1=(x0*width)//7,(x1*width+6)//7
    y0,y1=(y0*height)//7,(y1*height+6)//7
    if center:
        w,h=x1-x0,y1-y0
        x0,y0=(width-w)//2,(height-h)//2
        x1,y1=x0+w,y0+h
    return x0,y0,x1,y1

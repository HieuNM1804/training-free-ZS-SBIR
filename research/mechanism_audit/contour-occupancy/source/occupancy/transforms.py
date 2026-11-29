"""Classical contour completion controls, with no labels or learned parameters."""
import numpy as np
from scipy import ndimage as ndi
from PIL import Image
from torch.utils.data import Dataset
import torch

MODES=('native','closed_fill','soft_fill','dilate','inverse')

def render(rgb, mode):
    if mode=='native': return rgb
    if mode=='inverse': return 255-rgb
    ink=rgb.mean(axis=2)<192
    if mode=='dilate':
        mask=ndi.binary_dilation(ink,iterations=2)
        return np.repeat(np.where(mask,0,255).astype(np.uint8)[...,None],3,axis=2)
    closed=ndi.binary_closing(ink,iterations=2)
    region=ndi.binary_fill_holes(closed)|ink
    if mode=='closed_fill':
        return np.repeat(np.where(region,0,255).astype(np.uint8)[...,None],3,axis=2)
    if mode=='soft_fill':
        result=rgb.copy()
        result[region & ~ink]=160
        return result
    raise ValueError(mode)

class Views(Dataset):
    def __init__(self,paths): self.paths=paths
    def __len__(self): return len(self.paths)
    def __getitem__(self,i):
        with Image.open(self.paths[i]) as im:
            raw=np.array(im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR))
        return {m:torch.from_numpy(render(raw,m).copy()).permute(2,0,1) for m in MODES}

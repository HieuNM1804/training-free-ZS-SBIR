"""The existing resize and normalization protocol without image interventions."""
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

class Images(Dataset):
    def __init__(self,paths):self.paths=paths
    def __len__(self):return len(self.paths)
    def __getitem__(self,i):
        with Image.open(self.paths[i]) as im:
            a=np.array(im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR))
        x=torch.from_numpy(a.copy()).permute(2,0,1).float()/255
        mean=torch.tensor([.48145466,.4578275,.40821073])[:,None,None]
        std=torch.tensor([.26862954,.26130258,.27577711])[:,None,None]
        return (x-mean)/std

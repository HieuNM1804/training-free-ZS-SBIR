"""Paired raster-detail controls from the same original query file."""
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

class ResolutionViews(Dataset):
    def __init__(self,paths):self.paths=paths
    def __len__(self):return len(self.paths)
    def __getitem__(self,index):
        with Image.open(self.paths[index]) as source:
            original=source.convert('RGB')
            low=original.resize((224,224),Image.Resampling.BILINEAR)
            result={'native224':low}
            for size in (320,448):
                result['original'+str(size)]=original.resize((size,size),Image.Resampling.BILINEAR)
                result['limited'+str(size)]=low.resize((size,size),Image.Resampling.BILINEAR)
        mean=torch.tensor([.48145466,.4578275,.40821073])[:,None,None]
        std=torch.tensor([.26862954,.26130258,.27577711])[:,None,None]
        return {key:(torch.from_numpy(np.array(im).copy()).permute(2,0,1).float()/255-mean)/std for key,im in result.items()}

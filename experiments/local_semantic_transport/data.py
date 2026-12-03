import torch
from torch.utils.data import Dataset
from image_data import Images

class Pairs(Dataset):
 def __init__(self,queries,photos,pairs):
  self.q=Images(queries);self.p=Images(photos);self.pairs=pairs
 def __len__(self):return 2*len(self.pairs)
 def __getitem__(self,i):
  row,side=divmod(i,2)
  return self.q[row],self.p[int(self.pairs[row,side])],row,side

def summarize(scores,labels):
 margin=scores[:,0]-scores[:,1]
 success=(margin>1e-7).double()+.5*(margin.abs()<=1e-7).double()
 return dict(count=len(margin),success=float(success.mean()),
  class_macro=float(torch.stack([success[labels==c].mean() for c in labels.unique()]).mean()),
  mean_margin=float(margin.double().mean()))

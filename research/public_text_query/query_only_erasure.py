"""Text-defined nuisance removal on queries; gallery access is impossible here.

Low-novelty diagnostic inspired by semantic subspace removal. No fitted image
mapping, optimizer, trainable parameters, image population, or photo-text table.
"""
import torch
from torch.nn.functional import normalize

class QueryOnlyErasure:
 @torch.inference_mode()
 def __init__(self,sketch_text,photo_text):
  difference=(sketch_text-photo_text).double().cpu()
  _,self.singular,self.basis=torch.linalg.svd(difference,full_matrices=False)
  self.basis=self.basis.to(sketch_text.device)

 @torch.inference_mode()
 def transform(self,query,rank):
  if rank==0:return query.double()
  basis=self.basis[:rank];out=[]
  for lo in range(0,len(query),128):
   x=query[lo:lo+128].double()
   padded=torch.zeros(128,x.shape[1],dtype=x.dtype,device=x.device)
   padded[:len(x)]=x
   residual=padded-(padded@basis.T)@basis
   assert bool((residual[:len(x)].norm(dim=1)>1e-10).all())
   out.append(normalize(residual,dim=1)[:len(x)])
  return torch.cat(out)

@torch.inference_mode()
def visual_score(query,gallery):
 """Only image gallery features and an already transformed query are accepted."""
 result=[]
 for lo in range(0,len(query),128):
  x=query[lo:lo+128].double()
  padded=torch.zeros(128,x.shape[1],device=x.device,dtype=x.dtype)
  padded[:len(x)]=x
  result.append((padded@gallery.double().T)[:len(x)].float())
 return torch.cat(result)

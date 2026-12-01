"""SpLiCE-inspired local nonnegative decoding, with no learned dictionary."""
import torch
from strict_text_index import FixedTextQuery
from lean_projection import project

class SparsePublicQuery(FixedTextQuery):
 @torch.inference_mode()
 def decode(self,query):
  score=project(query,self.source);vals,ids=score.topk(32,dim=1)
  weights=[];residual=[]
  for lo in range(0,len(query),128):
   count=min(128,len(query)-lo)
   atoms=self.source[ids[lo:lo+count]]
   padded=atoms.new_zeros((128,32,512));padded[:count]=atoms
   gram=padded@padded.transpose(1,2)
   inverse=torch.linalg.inv(gram.cpu()+torch.eye(32,dtype=torch.float64)).to(query.device)
   rhs=atoms.new_zeros((128,32));rhs[:count]=vals[lo:lo+count].double()
   penalty=.5*rhs.amax(1,keepdim=True).clamp_min(1e-12)
   z=torch.zeros_like(rhs);u=torch.zeros_like(rhs)
   for _ in range(512):
    x=((rhs+z-u)[:,None,:]@inverse).squeeze(1)
    old=z;z=(x+u-penalty).clamp_min(0);u+=x-z
   residual.append(float(torch.maximum((x-z)[:count].abs().max(),(z-old)[:count].abs().max())))
   weights.append(z[:count])
  z=torch.cat(weights)
  assert (z.sum(1)>0).all(),'Empty sparse hypothesis'
  self.last_residual=max(residual)
  return ids,z

 @torch.inference_mode()
 def score(self,queries,photo_evidence,k=16):
  if not len(queries):return queries.new_empty((0,len(photo_evidence)))
  ids,z=self.decode(queries)
  weights,positions=z.topk(k,dim=1);ids=ids.gather(1,positions)
  prior=(weights.clamp_min(1e-30).log()-weights[:,:1].clamp_min(1e-30).log()).float()
  prior[weights==0]=-torch.inf
  rows=[]
  for lo in range(0,len(queries),16):
   table=photo_evidence[:,ids[lo:lo+16]].permute(1,0,2)
   rows.append((table+prior[lo:lo+16,None,:]).amax(2))
  return torch.cat(rows)

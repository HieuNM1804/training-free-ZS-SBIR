import numpy as np
import torch
from scipy.optimize import nnls

def build(features,source):
 q=features.double();q=q/q.norm(dim=-1,keepdim=True);a=source.double()
 q=q.cpu().numpy();a=a.cpu().numpy();native_ids=torch.from_numpy(q@a.T).topk(8,-1).indices.numpy()
 ids=np.zeros((len(q),8),dtype=np.int64);trace=np.zeros((len(q),8,8));fixed=np.zeros((len(q),8));errors=dict(kkt=0.,monotonic=0.)
 def fit(atoms,target):
  coefficient,_=nnls(atoms.T,target,maxiter=1000)
  derivative=atoms@(atoms.T@coefficient-target)
  violation=max(np.max(np.maximum(0.,-derivative)),np.max(np.abs(derivative*coefficient)))
  errors['kkt']=max(errors['kkt'],float(violation));assert violation<1e-8
  return coefficient
 for row,target in enumerate(q):
  selected=[];residual=target.copy();previous=float(residual@residual)
  fixed[row]=fit(a[native_ids[row]],target)
  for step in range(8):
   scores=a@residual;scores[selected]=-np.inf;chosen=int(scores.argmax());selected.append(chosen)
   coefficient=fit(a[selected],target);residual=target-coefficient@a[selected]
   objective=float(residual@residual);errors['monotonic']=max(errors['monotonic'],objective-previous)
   assert objective<=previous+1e-10;previous=objective;trace[row,step,:step+1]=coefficient
  ids[row]=selected
 assert np.all(fixed.sum(1)>0) and np.all(trace[:,-1].sum(1)>0)
 logits=torch.from_numpy(q@a.T);native_ids=torch.from_numpy(native_ids);ids=torch.from_numpy(ids)
 fixed=torch.from_numpy(fixed);weights=torch.from_numpy(trace[:,-1]);dense={};selection={}
 for name,support,coefficient in [('native',native_ids,None),('native_nnls',native_ids,fixed),('pursuit_posterior',ids,None),('pursuit_nnls',ids,weights)]:
  p=(100*logits.gather(1,support)).softmax(-1) if coefficient is None else coefficient/coefficient.sum(1,keepdim=True)
  dense[name]=torch.zeros_like(logits).scatter_(1,support,p);order=p.argsort(-1,descending=True)
  selection[name]=dict(ids=support.gather(1,order),weights=p.gather(1,order))
 return dense,selection,dict(ids=ids,native_ids=native_ids,trace=torch.from_numpy(trace),fixed=fixed,errors=errors)

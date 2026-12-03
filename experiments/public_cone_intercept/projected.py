import torch
from pursuit import build as sparse_build
from analysis import posterior

@torch.inference_mode()
def build(features,source):
 q=features.double();q=q/q.norm(dim=-1,keepdim=True);a=source.double()
 mu=a.mean(0);mu=mu/mu.norm()
 projected_a=a-(a@mu)[:,None]*mu
 atom_norm=projected_a.norm(dim=-1)
 projected_q=q-(q@mu)[:,None]*mu
 query_norm=projected_q.norm(dim=-1)
 assert min(float(atom_norm.min()),float(query_norm.min()))>1e-12
 aa=projected_a/atom_norm[:,None];qq=projected_q/query_norm[:,None]
 old,selected,construction=sparse_build(qq,aa)
 native,ids,weights=posterior(q,a)
 dense={'native':native};selection={'native':dict(ids=ids,weights=weights)}
 mapping={'native':'projected_posterior','native_nnls':'projected_fixed_nnls',
          'pursuit_posterior':'projected_pursuit_posterior','pursuit_nnls':'projected_pursuit_nnls'}
 for name,p in old.items():
  support=selected[name]['ids'];values=selected[name]['weights']
  if name.endswith('nnls'):
   values=values/atom_norm[support];values=values/values.sum(-1,keepdim=True)
   p=torch.zeros_like(p).scatter_(1,support,values)
  order=values.argsort(-1,descending=True);new=mapping[name]
  dense[new]=p;selection[new]=dict(ids=support.gather(1,order),weights=values.gather(1,order))
 support=construction['ids'];d=construction['trace'][:,-1]
 c=d/atom_norm[support]*query_norm[:,None]
 prediction=(c[:,:,None]*a[support]).sum(1)
 intercept=(q-prediction)@mu
 full=q-prediction-intercept[:,None]*mu
 reduced=projected_q-query_norm[:,None]*(d[:,:,None]*aa[support]).sum(1)
 error=float((full-reduced).abs().max());assert error<1e-12,error
 projector=torch.eye(512,dtype=torch.float64)-mu[:,None]*mu[None,:]
 idem=float((projector@projector-projector).abs().max());assert idem<1e-12
 construction['errors'].update(intercept_identity=error,projector_idempotence=idem)
 construction.update(mean_direction=mu,atom_norm=atom_norm,query_norm=query_norm)
 return dense,selection,construction

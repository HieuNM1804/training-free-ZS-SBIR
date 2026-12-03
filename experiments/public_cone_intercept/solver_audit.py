import torch
from nnls_certificate import solve

@torch.inference_mode()
def audit(output,baseline):
 source=torch.load(baseline/'raw-text-bank.pt',map_location='cuda',weights_only=True)['source'].double()
 mean=source.mean(0);mean=mean/mean.norm()
 source=source-(source@mean)[:,None]*mean
 source=source/source.norm(dim=-1,keepdim=True)
 checks={}
 for split in ['sketchy_1','sketchy_2','tuberlin']:
  e=torch.load(output/(split+'-evidence.pt'),weights_only=True)
  raw=torch.load(output/(split+'-raw.pt'),weights_only=True)
  q=raw['original'].double().cuda();q=q/q.norm(dim=-1,keepdim=True)
  q=q-(q@mean)[:,None]*mean;q=q/q.norm(dim=-1,keepdim=True)
  c=e['construction'];ids=c['ids'].cuda();errors=dict(coefficients=0.,selection=0.,kkt=0.)
  for lo in range(0,len(q),32):
   hi=min(lo+32,len(q));target=q[lo:hi];selected=ids[lo:hi];residual=target.clone()
   for step in range(8):
    scores=residual@source.T
    if step:scores.scatter_(1,selected[:,:step],float('-inf'))
    gap=scores.max(1).values-scores.gather(1,selected[:,step:step+1]).squeeze(1)
    errors['selection']=max(errors['selection'],float(gap.max()))
    atoms=torch.zeros(hi-lo,8,512,dtype=torch.float64,device='cuda');atoms[:,:step+1]=source[selected[:,:step+1]]
    coefficient,kkt=solve(atoms@atoms.transpose(-1,-2),(atoms*target[:,None]).sum(-1))
    expected=c['trace'][lo:hi,step].cuda()
    errors['coefficients']=max(errors['coefficients'],float((coefficient-expected).abs().max()));errors['kkt']=max(errors['kkt'],kkt)
    residual=target-(coefficient[:,:,None]*atoms).sum(1)
   atoms=source[c['native_ids'][lo:hi].cuda()]
   coefficient,kkt=solve(atoms@atoms.transpose(-1,-2),(atoms*target[:,None]).sum(-1))
   errors['coefficients']=max(errors['coefficients'],float((coefficient-c['fixed'][lo:hi].cuda()).abs().max()))
  assert errors['selection']<1e-10 and errors['coefficients']<1e-7 and errors['kkt']<1e-7,errors
  checks[split]=errors;print('NNLS_CERTIFIED',split,errors,flush=True)
 return checks

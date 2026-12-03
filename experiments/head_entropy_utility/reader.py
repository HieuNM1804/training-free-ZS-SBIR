import torch
from torch.nn.functional import linear,normalize

class Reader:
 def __init__(self,model,source=None):
  self.model=model;self.visual=model.visual;self.state=None
  def capture(module,args):self.state=args[0].detach().clone()
  self.handle=self.visual.transformer.resblocks[-1].register_forward_pre_hook(capture)
 def close(self):self.handle.remove()
 @torch.inference_mode()
 def __call__(self,pixels,verify=False):
  native=normalize(self.model.encode_image(pixels),dim=-1);x=self.state
  block=self.visual.transformer.resblocks[-1];n=len(pixels)
  z=linear(block.ln_1(x),block.attn.in_proj_weight,block.attn.in_proj_bias)
  q,k,v=z.reshape(50,n,3,12,64).permute(2,1,3,0,4).unbind(0)
  logits=(q@k.transpose(-1,-2))/8;probability=logits.softmax(-1)
  response=torch.einsum('bhj,bhjd->bhd',probability[:,:,0],v)
  def decode(message):
   cls=x[0]+linear(message.reshape(n,768),block.attn.out_proj.weight,block.attn.out_proj.bias)
   cls=cls+block.mlp(block.ln_2(cls))
   return normalize(self.visual.ln_post(cls)@self.visual.proj,dim=-1)
  features={'native':native}
  for h in range(12):
   changed=response.clone();changed[:,h]=0;features['remove_'+str(h)]=decode(changed)
  def entropy(logits,axes):
   logp=logits.double().log_softmax(-1);return -(logp.exp()*logp/torch.log(torch.tensor(2.,device=logits.device,dtype=torch.float64))).mean(axes)
  kk=(k[:,:,1:]@k[:,:,1:].transpose(-1,-2))/8
  observations=dict(kk_entropy=entropy(kk,(-1,-2)),cls_entropy=entropy(logits[:,:,0,1:],-1),qk_entropy=entropy(logits,(-1,-2)))
  checks={}
  if verify:
   checks['native_reconstruction']=float((decode(response)-native).abs().max())
   assert checks['native_reconstruction']<1e-6,checks
  return features,observations,checks

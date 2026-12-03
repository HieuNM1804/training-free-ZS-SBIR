import math,torch
from torch.nn.functional import linear,normalize
from density import detectors,repair

class Reader:
 def __init__(self,model):
  self.model=model;self.visual=model.visual;self.block=self.visual.transformer.resblocks[-1]
  self.handle=self.block.register_forward_pre_hook(self.capture)
  self.perm=torch.randperm(49,generator=torch.Generator().manual_seed(137))
 def capture(self,m,args):self.incoming=args[0].detach()
 def close(self):self.handle.remove()
 @torch.inference_mode()
 def __call__(self,pixels,verify=False):
  native=normalize(self.model.encode_image(pixels).float(),dim=-1);x=self.incoming
  patches=x[1:].permute(1,0,2);published,canonical,values,author_error=detectors(patches,verify)
  masks=dict(published_density_repair=published,canonical_lof_repair=canonical,
   permuted_mask_repair=published[:,self.perm.to(pixels.device)])
  def finish(tokens):
   out=self.block(tokens)
   return normalize(self.visual.ln_post(out[0])@self.visual.proj,dim=-1)
  replay=finish(x);errors=dict(native_replay=float((native-replay).abs().max()),author_detector=author_error)
  empty,_=repair(patches,torch.zeros_like(published));assert torch.equal(empty,patches)
  features={'native':native};changed={}
  for name,mask in masks.items():
   patched,actual=repair(patches,mask);changed[name]=actual
   features[name]=finish(torch.cat([x[:1],patched.permute(1,0,2)],0))
  a=self.block.attn;length,batch,width=x.shape;heads=a.num_heads;dim=width//heads
  def shape(t):return t.permute(1,0,2).reshape(batch,length,heads,dim).permute(0,2,1,3)
  q,k,_=map(shape,linear(self.block.ln_1(x),a.in_proj_weight,a.in_proj_bias).chunk(3,-1))
  alpha=(q[:,:,:1]@k.transpose(-1,-2)/math.sqrt(dim)).squeeze(-2).softmax(-1)[:,:,1:].mean(1)
  mean=pixels.new_tensor([.48145466,.4578275,.40821073])[None,:,None,None]
  std=pixels.new_tensor([.26862954,.26130258,.27577711])[None,:,None,None]
  rgb=(pixels*std+mean).clamp(0,1)
  def pool(t):return t.reshape(batch,7,32,7,32).mean((2,4)).flatten(1)
  observations=dict(density_scores=values,masks=masks,changed=changed,attention=alpha,
   norms=patches.norm(dim=-1),darkness=pool(1-rgb.mean(1)),ink=pool((rgb.amin(1)<254/255).float()))
  if verify:observations['patch_fixture']=patches[:1].clone()
  assert errors['native_replay']<3e-6,errors
  return features,observations,errors

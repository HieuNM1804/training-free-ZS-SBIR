"""Separate self removal and patch renormalization in final CLS attention."""
import math,torch
from torch.nn.functional import linear,normalize,max_pool2d,avg_pool2d,scaled_dot_product_attention

class RedistributionReader:
 names=('native','remove_self','gain_only','redistribute')
 def __init__(self,model):
  self.model=model;self.block=model.visual.transformer.resblocks[-1]
  self.handle=self.block.register_forward_pre_hook(self.capture)
 def capture(self,module,args):self.incoming=args[0].detach()
 def close(self):self.handle.remove()

 @torch.inference_mode()
 def __call__(self,pixels):
  visual=self.model.visual;native=normalize(self.model.encode_image(pixels).float(),dim=-1)
  incoming=self.incoming;x=self.block.ln_1(incoming);length,batch,width=x.shape
  attn=self.block.attn;heads=attn.num_heads;dim=width//heads
  def reshape(z):return z.permute(1,0,2).reshape(batch,length,heads,dim).permute(0,2,1,3)
  q,k,v=map(reshape,linear(x,attn.in_proj_weight,attn.in_proj_bias).chunk(3,-1))
  alpha=(q[:,:,:1]@k.transpose(-1,-2)/math.sqrt(dim)).softmax(-1).squeeze(2)
  vb=attn.in_proj_bias[2*width:];unbiased=v-vb.reshape(1,heads,1,dim)
  self_message=alpha[:,:,:1]*unbiased[:,:,0]
  patch_message=(alpha[:,:,1:,None]*unbiased[:,:,1:]).sum(2)
  mass=alpha[:,:,1:].sum(-1,keepdim=True);assert bool((mass>0).all())
  gain=mass.reciprocal()
  affine=linear(vb,attn.out_proj.weight,attn.out_proj.bias)
  attention=self.block.attention(x)[0]
  def projected(message):return linear(message.reshape(batch,width),attn.out_proj.weight,None)
  reconstructed=projected(self_message+patch_message)+affine
  errors=dict(attention=float((reconstructed-attention).abs().max()))
  assert errors['attention']<1e-4
  changed=dict(remove_self=attention-projected(self_message),
    gain_only=attention+projected((gain-1)*(self_message+patch_message)),
    redistribute=attention-projected(self_message)+projected((gain-1)*patch_message))
  def suffix(message):
   residual=incoming[0]+message
   hidden=residual+self.block.mlp(self.block.ln_2(residual))
   return normalize((visual.ln_post(hidden)@visual.proj).float(),dim=-1)
  features={'native':native,**{name:suffix(message) for name,message in changed.items()}}
  errors['native_suffix']=float((suffix(attention)-native).abs().max());assert errors['native_suffix']<2e-6
  mask=torch.zeros(1,length,device=x.device);mask[:,0]=-torch.inf
  independent=scaled_dot_product_attention(q[:,:,:1],k,v,attn_mask=mask).squeeze(2)
  independent=linear(independent.reshape(batch,width),attn.out_proj.weight,attn.out_proj.bias)
  errors['masked_redistribution']=float((suffix(independent)-features['redistribute']).abs().max())
  assert errors['masked_redistribution']<2e-6
  mean=pixels.new_tensor([.48145466,.4578275,.40821073])[None,:,None,None]
  std=pixels.new_tensor([.26862954,.26130258,.27577711])[None,:,None,None]
  ink=(1-(pixels*std+mean).clamp(0,1)).amax(1,keepdim=True)
  occupied=max_pool2d(ink,32,32).flatten(1)>(1/255+1e-6)
  ink_mass=avg_pool2d(ink,32,32).flatten(1);ink_distribution=ink_mass/ink_mass.sum(-1,keepdim=True).clamp_min(1e-12)
  axis=torch.linspace(-1,1,7,device=x.device);y,z=torch.meshgrid(axis,axis,indexing='ij')
  positions=torch.stack([y.flatten(),z.flatten()],-1);radius=positions.square().sum(-1).sqrt()
  centroid=(ink_distribution@positions).norm(dim=-1)
  patch_radius=((alpha[:,:,1:]/mass)*radius).sum(-1)
  statistics=dict(self_mass=alpha[:,:,0],gain=gain.squeeze(-1),patch_radius=patch_radius,
    ink_centroid=centroid,ink_extent=occupied.float().mean(-1))
  return features,statistics,errors

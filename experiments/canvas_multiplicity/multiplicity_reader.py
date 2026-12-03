"""Fixed inverse count of exactly white raw patches; no deletion or pixel edits."""
import math, torch
from torch.nn.functional import normalize, linear


class CanvasMultiplicity:
 def __init__(self, model):
  self.model=model;self.v=model.visual
  self.mean=self.v.proj.new_tensor([.48145466,.4578275,.40821073])[None,:,None,None]
  self.std=self.v.proj.new_tensor([.26862954,.26130258,.27577711])[None,:,None,None]

 def white_mask(self,pixels):
  raw=(pixels*self.std+self.mean)*255
  byte=raw.round();assert float((byte-raw).abs().max())<2e-4
  patches=byte.unfold(2,32,32).unfold(3,32,32)
  return (patches==255).all(dim=(1,4,5)).flatten(1)

 def initial(self,pixels):
  x=self.v.conv1(pixels).flatten(2).permute(0,2,1)
  cls=self.v.class_embedding.to(x.dtype)+torch.zeros(len(x),1,x.shape[-1],device=x.device,dtype=x.dtype)
  return self.v.ln_pre(torch.cat([cls,x],1)+self.v.positional_embedding.to(x.dtype)).permute(1,0,2)

 def observe(self,module,y,bias,white):
  length,batch,width=y.shape;heads=module.num_heads;d=width//heads
  def reshape(z):return z.permute(1,0,2).reshape(batch,length,heads,d).permute(0,2,1,3)
  q,k,v=map(reshape,linear(y,module.in_proj_weight,module.in_proj_bias).chunk(3,-1))
  logits=(q[:,:,:1]@k.transpose(-1,-2)/math.sqrt(d)).squeeze(2)
  attention=(logits+bias[:,None]).softmax(-1)
  mass=(attention[:,:,1:]*white[:,None]).sum(-1)
  count=white.sum(-1).double();den=(count*(count-1)).clamp_min(1)
  values=[]
  for x in [k[:,:,1:],v[:,:,1:]]:
   x=normalize(x.double(),dim=-1);total=(x*white[:,None,:,None]).sum(2)
   similarity=(total.square().sum(-1)-count[:,None])/den[:,None]
   values.append(torch.where(count[:,None]>1,similarity,torch.zeros_like(similarity)).float())
  return torch.stack([mass,values[0],values[1]],-1)

 def forward(self,tokens,white,selected=None,observe=False):
  batch=tokens.shape[1];bias=tokens.new_zeros(batch,50)
  if selected is not None:
   count=selected.sum(-1).clamp_min(1).to(tokens.dtype)
   bias[:,1:]=-selected.to(tokens.dtype)*count.log()[:,None]
  x=tokens;observations=[]
  for block in self.v.transformer.resblocks:
   y=block.ln_1(x)
   if observe:observations.append(self.observe(block.attn,y,bias,white))
   if selected is None:attention=block.attention(y)
   else:attention=block.attn(y,y,y,need_weights=False,key_padding_mask=bias)[0]
   x=x+attention;x=x+block.mlp(block.ln_2(x))
  result=normalize((self.v.ln_post(x[0])@self.v.proj).float(),dim=-1)
  return result,torch.stack(observations,1) if observe else None

 @torch.inference_mode()
 def __call__(self,pixels,verify=False):
  white=self.white_mask(pixels);tokens=self.initial(pixels);features={};observations={};errors={}
  shifted=white.roll(17,dims=-1);assert torch.equal(white.sum(-1),shifted.sum(-1))
  for name,selection in [('native',None),('white_group',white),('shifted_group',shifted)]:
   features[name],observations[name]=self.forward(tokens,white,selection,True)
  if verify:
   original=normalize(self.model.encode_image(pixels).float(),dim=-1)
   errors['native_forward']=float((original-features['native']).abs().max())
   empty=torch.zeros_like(white)
   zero,_=self.forward(tokens,white,empty)
   errors['zero_bias']=float((zero-features['native']).abs().max())
   for name,selection in [('white_group',white),('shifted_group',shifted)]:
    reverse,_=self.forward(tokens.flip(1),white.flip(0),selection.flip(0))
    singleton,_=self.forward(tokens[:,:1],white[:1],selection[:1])
    errors[name+'_order']=float((reverse.flip(0)-features[name]).abs().max())
    errors[name+'_singleton']=float((singleton-features[name][:1]).abs().max())
   assert max(errors.values())<3e-6,errors
  identity=white.sum(-1)<=1
  if identity.any():
   errors['zero_one_white']=float((features['white_group'][identity]-features['native'][identity]).abs().max())
   assert errors['zero_one_white']<3e-6
  return features,observations,white,errors

 @torch.inference_mode()
 def fixtures(self):
  white=(torch.ones(1,3,224,224,device='cuda')-self.mean)/self.std
  assert self.white_mask(white).sum()==49
  changed=white.clone();changed[:,:,33,65]=-self.mean[:,:,0,0]/self.std[:,:,0,0]
  assert self.white_mask(changed).sum()==48 and not self.white_mask(changed)[0,9]
  # A fixed unique key/value pair is repeated seven times. No image is generated.
  query=torch.arange(1,25,device='cuda',dtype=torch.float64).reshape(3,8)/24
  keys=torch.arange(1,33,device='cuda',dtype=torch.float64).reshape(4,8).sin()
  values=torch.arange(1,25,device='cuda',dtype=torch.float64).reshape(4,6).cos()
  unique=(query@keys.T/math.sqrt(8)).softmax(-1)@values
  expanded=torch.tensor([0,1,1,1,1,1,1,1,2,3],device='cuda')
  offset=torch.zeros(10,device='cuda',dtype=torch.float64);offset[1:8]=-math.log(7)
  duplicate=(query@keys[expanded].T/math.sqrt(8)+offset).softmax(-1)@values[expanded]
  error=float((unique-duplicate).abs().max());assert error<1e-12
  return dict(white_count=49,single_changed_pixel_patch=9,duplicate_count_identity_error=error)

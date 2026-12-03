"""Fixed per-image source coalitions, with full nonlinear all-layer key masking."""
import torch
from torch.nn.functional import normalize,max_pool2d,one_hot

@torch.inference_mode()
def partition(patches,k=7):
 x=patches.double();batch,length,width=x.shape;rows=torch.arange(batch,device=x.device)
 first=(x-x.mean(1,keepdim=True)).square().sum(-1).argmax(-1)
 centers=[x[rows,first]];closest=(x-centers[0][:,None]).square().sum(-1)
 for _ in range(1,k):
  selected=closest.argmax(-1);centers.append(x[rows,selected]);closest=torch.minimum(closest,(x-centers[-1][:,None]).square().sum(-1))
 centers=torch.stack(centers,1);previous=None
 for iteration in range(100):
  distance=(x[:,:,None]-centers[:,None]).square().sum(-1);assignment=distance.argmin(-1)
  if previous is not None and torch.equal(assignment,previous):break
  membership=one_hot(assignment,k).double();counts=membership.sum(1)
  means=membership.transpose(1,2)@x/counts[:,:,None].clamp_min(1)
  centers=torch.where(counts[:,:,None]>0,means,centers);previous=assignment
 else:raise RuntimeError('Lloyd assignments did not stabilize within the fixed limit')
 return assignment,iteration+1

class CoalitionReader:
 def __init__(self,model):
  self.model=model;self.v=model.visual
  # The checked baseline encoder iterates resblocks directly rather than invoking
  # Transformer.forward. The final block is the same specified residual tap.
  self.handle=self.v.transformer.resblocks[-1].register_forward_hook(self.capture)
  self.permutation=torch.randperm(49,generator=torch.Generator().manual_seed(137)).to(self.v.proj.device)
  mean=self.v.proj.new_tensor([.48145466,.4578275,.40821073])[None,:,None,None]
  std=self.v.proj.new_tensor([.26862954,.26130258,.27577711])[None,:,None,None]
  self.white_pixels=(torch.ones((1,3,224,224),device=mean.device)-mean)/std
  self.white_tokens=self.initial(self.white_pixels)
  self.white_feature=normalize(model.encode_image(self.white_pixels).float(),dim=-1)
 def capture(self,module,args,output):self.final=output.detach().permute(1,0,2)
 def close(self):self.handle.remove()
 def initial(self,pixels):
  v=self.v;x=v.conv1(pixels).flatten(2).permute(0,2,1)
  cls=v.class_embedding.to(x.dtype)+torch.zeros(len(x),1,x.shape[-1],device=x.device,dtype=x.dtype)
  return v.ln_pre(torch.cat([cls,x],1)+v.positional_embedding.to(x.dtype)).permute(1,0,2)
 def masked(self,tokens,mask):
  assert not mask[:,0].any();x=tokens
  for block in self.v.transformer.resblocks:
   y=block.ln_1(x);attention=block.attn(y,y,y,need_weights=False,key_padding_mask=mask)[0]
   x=x+attention;x=x+block.mlp(block.ln_2(x))
  return normalize((self.v.ln_post(x[0])@self.v.proj).float(),dim=-1)
 def delete(self,tokens,mask):
  assert tokens.shape[1]==1
  x=self.v.transformer(tokens[~mask[0]])
  return normalize((self.v.ln_post(x[0])@self.v.proj).float(),dim=-1)

 @torch.inference_mode()
 def __call__(self,pixels,verify=False):
  native=normalize(self.model.encode_image(pixels).float(),dim=-1);patches=self.final[:,1:].clone()
  assignment,iterations=partition(patches);tokens=self.initial(pixels);batch=len(pixels)
  masks=(assignment[:,:,None]==torch.arange(7,device=pixels.device)).permute(0,2,1)
  controls=masks[:,:,self.permutation]
  assert torch.equal(masks.sum(-1),controls.sum(-1)) and (masks.sum(1)==1).all()
  outputs={};errors={}
  for name,groups in [('coherent',masks),('permuted',controls)]:
   real=[];white=[]
   for group in range(7):
    mask=torch.cat([torch.zeros(batch,1,device=pixels.device,dtype=torch.bool),groups[:,group]],-1)
    real.append(self.masked(tokens,mask));white.append(self.masked(self.white_tokens.expand(-1,batch,-1),mask))
    if verify and group==0:
     errors[name+'_physical_deletion']=float((real[-1][:1]-self.delete(tokens[:,:1],mask[:1])).abs().max())
   outputs[name]=torch.stack(real,1);outputs[name+'_white']=torch.stack(white,1)
  if verify:
   zero=torch.zeros(batch,50,device=pixels.device,dtype=torch.bool)
   errors['all_false_mask']=float((native-self.masked(tokens,zero)).abs().max())
   all_patches=zero.clone();all_patches[:,1:]=True
   isolated=self.masked(tokens,all_patches)
   errors['all_patches_image_independence']=float((isolated-isolated[:1]).abs().max())
   errors['all_patches_physical_deletion']=float((isolated[:1]-self.delete(tokens[:,:1],all_patches[:1])).abs().max())
   reversed_assignment,_=partition(patches.flip(0));assert torch.equal(assignment,reversed_assignment.flip(0))
   fixed=torch.cat([zero[:,:1],masks[:,0]],-1)
   errors['mask_batch_order']=float((outputs['coherent'][:,0]-self.masked(tokens.flip(1),fixed.flip(0)).flip(0)).abs().max())
   assert max(errors.values())<3e-6,errors
  mean=pixels.new_tensor([.48145466,.4578275,.40821073])[None,:,None,None]
  std=pixels.new_tensor([.26862954,.26130258,.27577711])[None,:,None,None]
  ink=(1-(pixels*std+mean).clamp(0,1)).amax(1,keepdim=True)
  occupied=max_pool2d(ink,32,stride=32).flatten(1)>(1/255+1e-6)
  count=masks.sum(-1);ink_count=(masks&occupied[:,None]).sum(-1)
  return native,outputs,dict(assignment=assignment,count=count,ink_count=ink_count,iterations=iterations),errors

import math,torch
from torch.nn.functional import linear,normalize

class Reader:
 def __init__(self,model):
  self.model=model;self.visual=model.visual;self.capture=False;self.memory={};self.handles=[]
  for i,b in enumerate(self.visual.transformer.resblocks):
   def hook(m,args,index=i):
    if self.capture:self.memory[index]=args[0].detach().clone()
   self.handles.append(b.register_forward_pre_hook(hook))
 def close(self):
  for h in self.handles:h.remove()
 def stem(self,pixels):
  v=self.visual;x=v.conv1(pixels).flatten(2).permute(0,2,1)
  cls=v.class_embedding[None,None].expand(len(pixels),1,-1)
  return v.ln_pre(torch.cat([cls,x],1)+v.positional_embedding).permute(1,0,2)
 @torch.inference_mode()
 def context(self,pixels):
  self.capture=True;self.memory={}
  native=normalize(self.model.encode_image(pixels).float(),dim=-1)
  self.capture=False
  return native,self.memory
 @torch.inference_mode()
 def run(self,pixels,memory,mode):
  x=self.stem(pixels);mass=[]
  for index,b in enumerate(self.visual.transformer.resblocks):
   a=b.attn;length,batch,width=x.shape;heads=a.num_heads;dim=width//heads
   def shape(z):return z.permute(1,0,2).reshape(batch,length,heads,dim).permute(0,2,1,3)
   q,k,v=map(shape,linear(b.ln_1(x),a.in_proj_weight,a.in_proj_bias).chunk(3,-1))
   own=(q@k.transpose(-1,-2)/math.sqrt(dim)).softmax(-1)@v
   enabled=mode in ['all','self_duplicate'] or (mode=='final' and index==11)
   if enabled:
    context=x if mode=='self_duplicate' else memory[index]
    _,ck,cv=map(shape,linear(b.ln_1(context),a.in_proj_weight,a.in_proj_bias).chunk(3,-1))
    probs=(q[:,:,1:]@torch.cat([k,ck],2).transpose(-1,-2)/math.sqrt(dim)).softmax(-1)
    patch=probs@torch.cat([v,cv],2)
    own=torch.cat([own[:,:,:1],patch],2)
    mass.append(probs[:,:,:,50:].sum(-1).mean((1,2)))
   out=own.permute(2,0,1,3).reshape(length,batch,width)
   x=x+linear(out,a.out_proj.weight,a.out_proj.bias)
   x=x+b.mlp(b.ln_2(x))
  feature=normalize((self.visual.ln_post(x[0])@self.visual.proj).float(),dim=-1)
  return feature,torch.stack(mass,-1) if mass else None

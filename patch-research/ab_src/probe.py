from eval80 import *
from gallery import paths
from encoder import center

class Probe:
 def __init__(self,v):
  self.v=v; self.L=v.transformer.resblocks
  b=self.L[-1];att=b.attn;wq,wk,self.wv=att.in_proj_weight.chunk(3);self.W=att.out_proj.weight
  q=F.linear(b.ln_1(v.ln_pre(v.class_embedding+v.positional_embedding[0])),wq,att.in_proj_bias[:768]).view(12,64)
  self.bank=t.einsum('hc,hcw->hw',q,wk.view(12,64,768))/8
  self.mu,self.sd=[t.tensor(x,device='cuda')[:,None,None] for x in (data.CLIP_MEAN,data.CLIP_STD)]
 def first(self,rgb):
  if rgb.shape!=(224,224,3) or rgb.dtype!=t.uint8:raise ValueError('one RGB sketch required')
  v=self.v
  h=v.conv1(((rgb.permute(2,0,1).contiguous().float()/255-self.mu)/self.sd)[None]).flatten(2).transpose(1,2)
  return h,v.ln_pre(t.cat([v.class_embedding.view(1,1,-1),h],1)+v.positional_embedding).transpose(0,1)
 def fp(self,x):
  z=self.L[-1].ln_1(x[1:]).transpose(0,1);w=(z@self.bank.T).transpose(1,2).softmax(-1)
  val=F.linear(z,self.wv).view(len(z),49,12,64).transpose(1,2)
  return unit((center(F.linear((w.unsqueeze(2)@val).reshape(len(z),768),self.W))*self.v.ln_post.weight)@self.v.proj)
 def step(self,b,x,mask):
  h=b.ln_1(x);n=len(h[0]);Q,K,V=F.linear(h.transpose(0,1),b.attn.in_proj_weight,b.attn.in_proj_bias).view(n,50,3,12,64).permute(2,0,3,1,4).unbind()
  a=F.scaled_dot_product_attention(Q,K,V,attn_mask=mask)
  z=x+b.attn.out_proj(a.transpose(1,2).reshape(n,50,768)).transpose(0,1)
  return z+b.mlp(b.ln_2(z))
 def novelty(self,h):
  # Typicality from within-image patch coherence. No masking, threshold or pixel changes.
  z=unit(h);d=1-(z*z.mean(1,True)).sum(-1)
  w=(d-d.mean(-1,True))/d.std(-1,keepdim=True).clamp_min(.0001)
  return F.pad(w.clamp(-2,2),(1,0))[:,None,None,:].contiguous()

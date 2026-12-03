"""Per-neuron frozen-routing paths from the penultimate MLP to final CLS."""
import math,torch
from torch.nn.functional import linear,normalize

def center(x):return x-x.mean(-1,keepdim=True)

class NeuronSupport:
 def __init__(self,model,source):
  self.model=model;self.v=model.visual;self.previous=self.v.transformer.resblocks[-2];self.last=self.v.transformer.resblocks[-1]
  self.source=source.double();self.text=self.source-self.source.mean(0)
  self.handles=[self.previous.mlp.gelu.register_forward_hook(self.capture_activation),
    self.last.register_forward_pre_hook(self.capture_incoming),self.v.ln_post.register_forward_pre_hook(self.capture_final),
    self.last.attn.register_forward_hook(self.capture_attention)]
  self.w=self.previous.mlp.c_proj.weight.T.detach()
  attn=self.last.attn;self.width=attn.embed_dim;self.heads=attn.num_heads;self.dim=self.width//self.heads
  self.directions=self.build_directions(self.w)
  # Channel shifts disappear before both LayerNorm-dependent maps.
  shifted=self.build_directions(self.w+.125)
  self.gauge_error=float((shifted-self.directions).abs().max());assert self.gauge_error<2e-6
  self.word_directions=self.directions@self.text.float().T
 def capture_activation(self,module,args,output):self.activation=output.detach()
 def capture_incoming(self,module,args):self.incoming=args[0].detach()
 def capture_final(self,module,args):self.final=args[0].detach()
 def capture_attention(self,module,args,output):self.attended=output[0].detach()
 def close(self):
  for h in self.handles:h.remove()
 def build_directions(self,w):
  attn=self.last.attn;x=center(w)*self.last.ln_1.weight
  directions=[]
  for h in range(self.heads):
   lo=h*self.dim;hi=(h+1)*self.dim
   value=linear(x,attn.in_proj_weight[2*self.width+lo:2*self.width+hi],None)
   out=linear(value,attn.out_proj.weight[:,lo:hi],None)
   directions.append((center(out)*self.v.ln_post.weight)@self.v.proj)
  return torch.stack(directions)

 @torch.inference_mode()
 def __call__(self,pixels):
  raw=self.model.encode_image(pixels).float();native=normalize(raw,dim=-1)
  incoming=self.incoming;act=self.activation;length,batch,width=incoming.shape
  attn=self.last.attn;x=self.last.ln_1(incoming)
  def reshape(z):return z.permute(1,0,2).reshape(batch,length,self.heads,self.dim).permute(0,2,1,3)
  q,k,v=map(reshape,linear(x,attn.in_proj_weight,attn.in_proj_bias).chunk(3,-1))
  attention=(q[:,:,:1]@k.transpose(-1,-2)/math.sqrt(self.dim)).softmax(-1).squeeze(2)
  reconstructed=linear((attention[:,:,:,None]*v).sum(2).reshape(batch,width),attn.out_proj.weight,attn.out_proj.bias)
  attention_error=float((reconstructed-self.attended[0]).abs().max());assert attention_error<2e-5,attention_error
  scale=(incoming.var(-1,unbiased=False)+self.last.ln_1.eps).sqrt().T
  final_scale=(self.final.var(-1,unbiased=False)+self.v.ln_post.eps).sqrt()
  denom=final_scale*raw.norm(dim=-1)
  coefficients=torch.einsum('bhi,bin->bhn',attention/scale[:,None,:],act.permute(1,0,2))/denom[:,None,None]
  native_scores=normalize(native.double(),dim=-1)@self.text.T
  assert torch.equal(native_scores.topk(8).indices,(normalize(native.double(),dim=-1)@self.source.T).topk(8).indices)
  # Independent propagation first aggregates neurons in their original residual
  # coordinates, then follows the same value path using the native probabilities.
  message=linear(act,self.previous.mlp.c_proj.weight,None)
  normalized=center(message)*self.last.ln_1.weight/scale.T[:,:,None]
  values=reshape(linear(normalized,attn.in_proj_weight[2*width:],None))
  pooled=(attention[:,:,:,None]*values).sum(2).reshape(batch,width)
  direct=linear(pooled,attn.out_proj.weight,None)
  direct=(center(direct)*self.v.ln_post.weight)@self.v.proj/denom[:,None]
  independent=direct@self.text.float().T
  output={k:[] for k in ['path_sum','positive_sum','effective_positive_support','largest_positive','largest_fraction','signed_fraction']}
  error=0.;peak_ids=[]
  for lo in range(0,601,64):
   contribution=torch.einsum('bhn,hnc->bnc',coefficients,self.word_directions[:,:,lo:lo+64])
   signed=contribution.sum(1);positive=contribution.clamp_min(0);positive_sum=positive.sum(1)
   peak,index=positive.max(1);absolute=contribution.abs().sum(1)
   error=max(error,float((signed-independent[:,lo:lo+64]).abs().max()))
   output['path_sum'].append(signed);output['positive_sum'].append(positive_sum)
   output['effective_positive_support'].append(positive_sum.square()/positive.square().sum(1).clamp_min(1e-30))
   output['largest_positive'].append(peak);output['largest_fraction'].append(peak/positive_sum.clamp_min(1e-30))
   output['signed_fraction'].append(signed/absolute.clamp_min(1e-30));peak_ids.append(index)
  assert error<1e-5,error
  output={k:torch.cat(v,-1) for k,v in output.items()}
  output['native']=native_scores
  return native,output,torch.cat(peak_ids,-1),dict(path_sum_reconstruction=error,channel_shift_invariance=self.gauge_error,native_attention_reconstruction=attention_error)

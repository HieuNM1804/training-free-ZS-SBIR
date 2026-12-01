"""Frozen MaskCLIP value readout adapted from the authors' ViT equations."""
import torch
from torch.nn.functional import linear,normalize
from blank_patch_encoder import occupied

class MaskClipReader:
 def __init__(self,model):
  self.model=model;self.tokens=None
  self.hook=model.visual.transformer.resblocks[-1].register_forward_pre_hook(self.capture)

 def capture(self,module,args):self.tokens=args[0].detach()

 @torch.inference_mode()
 def __call__(self,pixels):
  native=normalize(self.model.encode_image(pixels).float(),dim=1)
  v=self.model.visual;block=v.transformer.resblocks[-1];x=self.tokens
  width=x.shape[-1];normalized=block.ln_1(x)
  values=linear(normalized,block.attn.in_proj_weight[2*width:],block.attn.in_proj_bias[2*width:])
  values=x+block.attn.out_proj(values)
  values=values+block.mlp(block.ln_2(values))
  features=(v.ln_post(values)@v.proj).permute(1,0,2)[:,1:].float()
  mask=occupied(pixels);mask[~mask.any(1)]=True
  all_pool=normalize(features.mean(1),dim=1)
  ink_pool=normalize((features*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True),dim=1)
  return {'native':native,'maskclip_all':all_pool,'maskclip_ink':ink_pool}

 def close(self):self.hook.remove()

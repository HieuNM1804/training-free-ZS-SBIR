import torch
from torch.nn.functional import multi_head_attention_forward,normalize

@torch.inference_mode()
def audit(output,baseline,root):
 from native_clip import build_model
 from image_data import Images
 ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
 model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
 block=model.visual.transformer.resblocks[-1];state={};checks={}
 def capture(module,args):state['x']=args[0].detach().clone()
 handle=block.register_forward_pre_hook(capture)
 for split in ['sketchy_1','sketchy_2','tuberlin']:
  e=torch.load(output/(split+'-evidence.pt'),weights_only=True)
  raw=torch.load(output/(split+'-raw.pt'),weights_only=True)
  dataset=Images(e['paths'][:32]);pixels=torch.stack([dataset[i] for i in range(32)]).cuda()
  model.encode_image(pixels);x=state['x'];u=block.ln_1(x);errors={}
  for head in range(12):
   projection=block.attn.out_proj.weight.clone();projection[:,64*head:64*(head+1)]=0
   message,_=multi_head_attention_forward(u,u,u,768,12,block.attn.in_proj_weight,block.attn.in_proj_bias,
    None,None,False,0.,projection,block.attn.out_proj.bias,training=False,need_weights=False)
   cls=x[0]+message[0];cls=cls+block.mlp(block.ln_2(cls))
   features=normalize(model.visual.ln_post(cls)@model.visual.proj,dim=-1)
   errors[str(head)]=float((features.cpu()-raw['features']['remove_'+str(head)][:32]).abs().max())
  assert max(errors.values())<2e-6,errors
  checks[split]=errors;print('HEAD_AUDIT',split,errors,flush=True)
 handle.remove();del model
 return checks

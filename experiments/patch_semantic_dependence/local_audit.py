import torch
from torch.nn.functional import linear,normalize

@torch.inference_mode()
def audit(model,pixels,text):
 from reader import Reader
 reader=Reader(model);_,features=reader(pixels);x=reader.state;reader.close()
 block=model.visual.transformer.resblocks[-1];u=block.ln_1(x)
 _,weights=block.attn(u,u,u,need_weights=True,average_attn_weights=False)
 hidden=x[0][:,None,:].double()+block.attn.out_proj.bias.double()
 hidden=hidden.expand(-1,49,-1).clone()
 for head in range(12):
  lo=1536+head*64;hi=lo+64
  v=linear(u,block.attn.in_proj_weight[lo:hi],block.attn.in_proj_bias[lo:hi]).permute(1,0,2).double()
  mass=weights[:,head,0,0].double()[:,None,None]
  mixture=mass*v[:,:1]+(1-mass)*v[:,1:]
  hidden+=linear(mixture,block.attn.out_proj.weight[:,head*64:(head+1)*64].double(),None)
 hidden=hidden.float();hidden=hidden+block.mlp(block.ln_2(hidden))
 local=normalize(model.visual.ln_post(hidden)@model.visual.proj,dim=-1)
 error=float((local-features).abs().max());assert error<2e-6,error
 response=torch.einsum('bjd,bcd->bjc',local,text)
 return response,error

@torch.inference_mode()
def validate_local(output,baseline,root):
 import sys
 sys.path.insert(0,str(baseline))
 from native_clip import build_model
 from image_data import Images
 from norm_data import gallery_paths
 ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
 model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
 bank=torch.load(baseline/'raw-text-bank.pt',map_location='cuda',weights_only=True);errors={}
 for split in ['sketchy_1','sketchy_2','tuberlin']:
  e=torch.load(output/(split+'-evidence.pt'),weights_only=True)
  raw=torch.load(output/(split+'-profiles.pt'),weights_only=True);paths,_=gallery_paths(split)
  for role,kind in [('sketch','source'),('photo','target')]:
   names=e['paths'][:2] if role=='sketch' else [paths[int(j)] for j in e['pairs'][:2,0]]
   dataset=Images(names);pixels=torch.stack([dataset[i] for i in range(2)]).cuda()
   response,error=audit(model,pixels,bank[kind][raw['ids'][:2].cuda()])
   errors[split+'_'+role]=dict(feature=error,profile=float((response.cpu().double()-raw['profiles'][role][:2,0]).abs().max()))
   assert errors[split+'_'+role]['profile']<2e-6
 del model
 return errors

import torch
from torch.nn.functional import linear,normalize

@torch.inference_mode()
def audit(output,baseline,root):
    from native_clip import build_model
    from image_data import Images
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    block=model.visual.transformer.resblocks[-1];captured={};checks={}
    def hook(module,args):captured['x']=args[0].detach().clone()
    handle=block.register_forward_pre_hook(hook)
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        e=torch.load(output/(split+'-evidence.pt'),weights_only=True)
        raw=torch.load(output/(split+'-raw.pt'),weights_only=True)
        dataset=Images(e['paths'][:32]);pixels=torch.stack([dataset[i] for i in range(32)]).cuda()
        model.encode_image(pixels);x=captured['x'];u=block.ln_1(x)
        _,a=block.attn(u,u,u,need_weights=True,average_attn_weights=False)
        a=a.double();alpha=a[:,:,0,1:];alpha=alpha/alpha.sum(-1,keepdim=True)
        patch=a[:,:,1:,1:];m=(patch/patch.sum(-1,keepdim=True)).mean(-2)
        ratio=alpha/m;ratio=ratio/ratio.sum(-1,keepdim=True)
        o=e['observations'];err={}
        for name,ref in [('native_conditional',alpha),('marginal',m),('ratio',ratio)]:
            err[name]=float((ref.cpu()-o[name][:32].double()).abs().max())
        v=linear(u,block.attn.in_proj_weight[1536:],block.attn.in_proj_bias[1536:])
        v=v.reshape(50,32,12,64).permute(1,2,0,3)
        weights=torch.cat([a[:,:,0,:1],(1-a[:,:,0,:1])*ratio],-1).float()
        h=torch.einsum('bhj,bhjd->bhd',weights,v).reshape(32,768)
        cls=x[0]+linear(h,block.attn.out_proj.weight,block.attn.out_proj.bias)
        cls=cls+block.mlp(block.ln_2(cls))
        feature=normalize(model.visual.ln_post(cls)@model.visual.proj,dim=-1)
        err['independent_feature']=float((feature.cpu()-raw['features']['marginal_ratio'][:32]).abs().max())
        err['marginal_mass']=float((m.sum(-1)-1).abs().max())
        assert max(err.values())<2e-6,err
        checks[split]=err
        print('ATTENTION_AUDIT',split,err,flush=True)
    handle.remove();del model
    return checks

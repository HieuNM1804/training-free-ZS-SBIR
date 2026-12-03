import torch
from torch.nn.functional import linear,normalize,multi_head_attention_forward

@torch.inference_mode()
def audit(output,baseline,root):
    from native_clip import build_model
    from image_data import Images
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    mode='mask_cls_edge';handles=[];checks={}
    def hook(module,args,result):
        x=args[0];n=x.shape[1]
        mask=torch.zeros(50,50,device=x.device,dtype=x.dtype)
        mask[1:,0]=float('-inf')
        out,weights=multi_head_attention_forward(x,x,x,768,12,module.in_proj_weight,module.in_proj_bias,
            None,None,False,0.,module.out_proj.weight,module.out_proj.bias,training=False,
            need_weights=mode=='zero_broadcast',attn_mask=mask if mode=='mask_cls_edge' else None,
            average_attn_weights=False)
        if mode=='zero_broadcast':
            weights=weights.clone();weights[:,:,1:,0]=0
            v=linear(x,module.in_proj_weight[1536:],module.in_proj_bias[1536:])
            v=v.reshape(50,n,12,64).permute(1,2,0,3)
            response=(weights@v).permute(2,0,1,3).reshape(50,n,768)
            out=linear(response,module.out_proj.weight,module.out_proj.bias)
        return torch.cat([result[0][:1],out[1:]],0),result[1]
    for block in model.visual.transformer.resblocks:handles.append(block.attn.register_forward_hook(hook))
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        e=torch.load(output/(split+'-evidence.pt'),weights_only=True)
        raw=torch.load(output/(split+'-raw.pt'),weights_only=True)
        dataset=Images(e['paths'][:32]);pixels=torch.stack([dataset[i] for i in range(32)]).cuda()
        errors={}
        for mode in ['mask_cls_edge','zero_broadcast']:
            f=normalize(model.encode_image(pixels),dim=-1)
            errors[mode]=float((f.cpu()-raw['features'][mode][:32]).abs().max())
        assert max(errors.values())<3e-6,errors
        checks[split]=errors;print('INDEPENDENT_FEATURES',split,errors,flush=True)
    for handle in handles:handle.remove()
    del model
    return checks

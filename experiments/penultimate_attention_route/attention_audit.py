import torch
from torch.nn.functional import normalize

@torch.inference_mode()
def audit(output,baseline,root):
    from native_clip import build_model
    from image_data import Images
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    previous=model.visual.transformer.resblocks[-2];final=model.visual.transformer.resblocks[-1]
    states={};checks={}
    def attention(module,args,result):states['a']=result[0].detach().clone()
    def incoming(module,args):states['x']=args[0].detach().clone()
    handles=[previous.attn.register_forward_hook(attention),final.register_forward_pre_hook(incoming)]
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        e=torch.load(output/(split+'-evidence.pt'),weights_only=True)
        raw=torch.load(output/(split+'-raw.pt'),weights_only=True)
        dataset=Images(e['paths'][:32]);pixels=torch.stack([dataset[i] for i in range(32)]).cuda()
        model.encode_image(pixels);x=states['x'];a=states['a']
        original=final.ln_1(x);changed=final.ln_1(torch.cat([x[:1],x[1:]-a[1:]],0))
        nobias=final.ln_1(torch.cat([x[:1],x[1:]-previous.attn.out_proj.bias],0))
        errors={}
        for name,k,v in [('remove_values',original,changed),('remove_keys_values',changed,changed),('remove_bias',original,nobias)]:
            message=final.attn(original[:1],k,v,need_weights=False)[0][0]
            cls=x[0]+message;cls=cls+final.mlp(final.ln_2(cls))
            feature=normalize(model.visual.ln_post(cls)@model.visual.proj,dim=-1)
            errors[name]=float((feature.cpu()-raw['features'][name][:32]).abs().max())
        assert max(errors.values())<3e-6,errors
        checks[split]=errors;print('INDEPENDENT_FEATURES',split,errors,flush=True)
    for handle in handles:handle.remove()
    del model
    return checks

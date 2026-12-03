import torch
from torch.nn.functional import normalize

@torch.inference_mode()
def audit(output,baseline,root):
    from native_clip import build_model
    from image_data import Images
    ck=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    model=build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False);del ck
    block=model.visual.transformer.resblocks[-1];captured={};checks={}
    def before(module,args):captured['x']=args[0].detach().clone()
    def attention(module,args,result):captured['a']=result[0].detach().clone()
    def after(module,args,result):captured['y']=result.detach().clone()
    handles=[block.register_forward_pre_hook(before),block.attn.register_forward_hook(attention),block.register_forward_hook(after)]
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        e=torch.load(output/(split+'-evidence.pt'),weights_only=True)
        raw=torch.load(output/(split+'-raw.pt'),weights_only=True)
        dataset=Images(e['paths'][:32]);pixels=torch.stack([dataset[i] for i in range(32)]).cuda()
        model.encode_image(pixels);x=captured['x'];h=x+captured['a'];y=captured['y']
        q=block.ln_1(x[:1]);kx=block.ln_1(x)
        ky=block.ln_1(torch.cat([x[:1],y[1:]],0));vh=block.ln_1(torch.cat([x[:1],h[1:]],0))
        errors={}
        for name,key,value in [('completed_values',kx,ky),('attention_only_values',kx,vh),('completed_keys_values',ky,ky)]:
            message=block.attn(q,key,value,need_weights=False)[0][0]
            cls=x[0]+message;cls=cls+block.mlp(block.ln_2(cls))
            feature=normalize(model.visual.ln_post(cls)@model.visual.proj,dim=-1)
            errors[name]=float((feature.cpu()-raw['features'][name][:32]).abs().max())
        assert max(errors.values())<3e-6,errors
        checks[split]=errors;print('INDEPENDENT_FEATURES',split,errors,flush=True)
    for handle in handles:handle.remove()
    del model
    return checks

import torch
from reader import transform

@torch.inference_mode()
def check_path(model,images,u,w):
    block=model.visual.transformer.resblocks[10];state={}
    before=block.register_forward_pre_hook(lambda m,a:state.__setitem__('input',a[0].clone()))
    after=block.register_forward_hook(lambda m,a,o:state.__setitem__('output',o.clone()))
    model.encode_image(images);x=state['input'];native=state['output']
    h=x+block.attention(block.ln_1(x));original=h.clone()
    native_explicit=h+block.mlp(block.ln_2(h))
    errors=dict(native_explicit=float((native-native_explicit).abs().max()))
    for name in ['remove','matched']:
        a,b,_=transform(h[1:],u,w);edited=h.clone();edited[1:]=a if name=='remove' else b
        expected=h+block.mlp(block.ln_2(edited))
        def patch(mod,args):
            current=args[0];aa,bb,_=transform(current[1:],u,w)
            new=current.clone();new[1:]=aa if name=='remove' else bb
            state['pre_mlp']=current.clone()
            return (new,)
        hook=block.ln_2.register_forward_pre_hook(patch)
        model.encode_image(images);hook.remove()
        errors[name+'_explicit']=float((expected-state['output']).abs().max())
        errors[name+'_attention_residual']=float((state['pre_mlp']-h).abs().max())
        errors[name+'_previous_layers']=float((state['input']-x).abs().max())
    before.remove();after.remove()
    assert torch.equal(h,original)
    assert max(errors.values())<2e-5,errors
    return errors

import torch
from torch.nn.functional import normalize

@torch.inference_mode()
def independent_feature(visual,bad,good,bad_final,name):
    previous=visual.transformer.resblocks[-2];final=visual.transformer.resblocks[-1]
    components=[];captured={}
    def before_mlp(module,args):captured['h']=args[0].detach().clone()
    hook=previous.ln_2.register_forward_pre_hook(before_mlp)
    for x in [bad,good]:
        y=previous(x);h=captured['h']
        components.append((x[1:],(h-x)[1:],(y-h)[1:]))
    hook.remove();code=int(name)
    patches=sum(components[(code>>i)&1][i] for i in range(3))
    value_input=torch.cat([bad_final[:1],patches],0)
    q=final.ln_1(bad_final[:1]);k=final.ln_1(bad_final);v=final.ln_1(value_input)
    message=final.attn(q,k,v,need_weights=False)[0][0]
    cls=bad_final[0]+message;cls=cls+final.mlp(final.ln_2(cls))
    return normalize(visual.ln_post(cls)@visual.proj,dim=-1)

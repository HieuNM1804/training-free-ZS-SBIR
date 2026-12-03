import torch
from torch.nn.functional import linear,normalize

@torch.inference_mode()
def construct(visual,bad,good,bad_final,good_final):
    previous=visual.transformer.resblocks[-2];final=visual.transformer.resblocks[-1]
    components=[];checks={};n=bad.shape[1]
    for index,(x,endpoint) in enumerate([(bad,bad_final),(good,good_final)]):
        u=previous.ln_1(x);a=previous.attn(u,u,u,need_weights=False)[0]
        m=previous.mlp(previous.ln_2(x+a))
        checks[str(index)+'_state']=float((x+a+m-endpoint).abs().max())
        components.append((x[1:],a[1:],m[1:]))
    assert max(checks.values())<1e-4,checks
    z=linear(final.ln_1(bad_final),final.attn.in_proj_weight,final.attn.in_proj_bias)
    q,k,v=z.reshape(50,n,3,12,64).permute(2,1,3,0,4).unbind(0)
    weights=(torch.einsum('bhd,bhjd->bhj',q[:,:,0],k)/8).softmax(-1)
    features={}
    for code in range(8):
        patches=sum(components[(code>>i)&1][i] for i in range(3))
        content=linear(final.ln_1(patches),final.attn.in_proj_weight[1536:],final.attn.in_proj_bias[1536:])
        content=content.reshape(49,n,12,64).permute(1,2,0,3)
        values=torch.cat([v[:,:,:1],content],2)
        response=torch.einsum('bhj,bhjd->bhd',weights,values).reshape(n,768)
        cls=bad_final[0]+linear(response,final.attn.out_proj.weight,final.attn.out_proj.bias)
        cls=cls+final.mlp(final.ln_2(cls))
        features[str(code)]=normalize(visual.ln_post(cls)@visual.proj,dim=-1)
    return features,checks

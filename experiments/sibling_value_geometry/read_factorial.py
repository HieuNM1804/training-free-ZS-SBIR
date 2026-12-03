import torch
from torch.nn.functional import linear,normalize

@torch.inference_mode()
def construct(visual,bad,good):
    block=visual.transformer.resblocks[-1];n=bad.shape[1];parts=[]
    for x in [bad,good]:
        z=linear(block.ln_1(x),block.attn.in_proj_weight,block.attn.in_proj_bias)
        parts.append(z.reshape(50,n,3,12,64).permute(2,1,3,0,4).unbind(0))
    q,k,v=parts[0]
    weights=(torch.einsum('bhd,bhjd->bhj',q[:,:,0],k)/8).softmax(-1)
    origin=linear(block.ln_1.bias,block.attn.in_proj_weight[1536:],block.attn.in_proj_bias[1536:]).reshape(1,12,1,64)
    out=block.attn.out_proj.weight.T.reshape(12,64,768)
    raw=[z[2][:,:,1:] for z in parts];content=[z-origin for z in raw]
    def radii(items):
        result=[torch.einsum('bhjd,hde->bhje',z,out).norm(dim=-1,keepdim=True) for z in items]
        assert min(float(z.min()) for z in result)>1e-12
        return result
    norm=radii(content);rawnorm=radii(raw)
    def decode(amplitude,direction,centered=True):
        items,scale=(content,norm) if centered else (raw,rawnorm)
        patch=items[direction]*(scale[amplitude]/scale[direction])
        if centered:patch=patch+origin
        values=torch.cat([v[:,:,:1],patch],2)
        response=torch.einsum('bhj,bhjd->bhd',weights,values).reshape(n,768)
        cls=bad[0]+linear(response,block.attn.out_proj.weight,block.attn.out_proj.bias)
        cls=cls+block.mlp(block.ln_2(cls))
        return normalize(visual.ln_post(cls)@visual.proj,dim=-1)
    features={str(code):decode(code&1,(code>>1)&1) for code in range(4)}
    features['raw_amplitude']=decode(1,0,False)
    features['raw_direction']=decode(0,1,False)
    checks={str(i):float((features[str(i)]-decode(i&1,(i>>1)&1,False)).abs().max()) for i in [0,3]}
    assert max(checks.values())<2e-6,checks
    return features,checks

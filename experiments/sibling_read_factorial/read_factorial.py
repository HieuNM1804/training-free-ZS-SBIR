import math
import torch
from torch.nn.functional import linear,normalize

@torch.inference_mode()
def construct(visual,bad,good):
    block=visual.transformer.resblocks[-1];n=bad.shape[1]
    parts=[]
    for x in [bad,good]:
        projected=linear(block.ln_1(x),block.attn.in_proj_weight,block.attn.in_proj_bias)
        parts.append(projected.reshape(50,n,3,12,64).permute(2,1,3,0,4).unbind(0))
    features={};attention={}
    for code in range(8):
        qi=code&1;pi=(code>>1)&1;ri=(code>>2)&1
        q=parts[qi][0][:,:,0]
        k=torch.cat([parts[ri][1][:,:,:1],parts[pi][1][:,:,1:]],2)
        v=torch.cat([parts[ri][2][:,:,:1],parts[pi][2][:,:,1:]],2)
        weights=((q.unsqueeze(-2)@k.transpose(-1,-2)).squeeze(-2)/math.sqrt(64)).softmax(-1)
        h=(weights.unsqueeze(-1)*v).sum(-2).reshape(n,768)
        residual=[bad,good][ri][0]
        cls=residual+linear(h,block.attn.out_proj.weight,block.attn.out_proj.bias)
        cls=cls+block.mlp(block.ln_2(cls))
        features[str(code)]=normalize(visual.ln_post(cls)@visual.proj,dim=-1)
        attention[str(code)]=weights
    return features,attention

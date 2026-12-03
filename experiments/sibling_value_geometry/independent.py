import torch
from torch.nn.functional import linear,normalize

@torch.inference_mode()
def independent_feature(visual,bad,good,name):
    block=visual.transformer.resblocks[-1];normalized=[block.ln_1(x) for x in [bad,good]]
    _,attention=block.attn(normalized[0],normalized[0],normalized[0],need_weights=True,average_attn_weights=False)
    weights=attention[:,:,0];message=torch.zeros_like(bad[0],dtype=torch.float64)
    if name.isdigit():amplitude=int(name)&1;direction=(int(name)>>1)&1;center=True
    else:amplitude=int(name=='raw_amplitude');direction=int(name=='raw_direction');center=False
    for head in range(12):
        start=1536+head*64;stop=start+64
        wv=block.attn.in_proj_weight[start:stop];bv=block.attn.in_proj_bias[start:stop]
        wo=block.attn.out_proj.weight[:,head*64:(head+1)*64]
        raw=[linear(linear(z,wv,bv),wo,None).double() for z in normalized]
        origin=linear(linear(block.ln_1.bias,wv,bv),wo,None).double() if center else 0.
        content=[x[1:]-origin for x in raw]
        radius=[x.norm(dim=-1,keepdim=True) for x in content]
        assert min(float(x.min()) for x in radius)>1e-12
        patches=content[direction]/radius[direction]*radius[amplitude]+origin
        allvalues=torch.cat([raw[0][:1],patches],0)
        message+=(allvalues*weights[:,head].T.unsqueeze(-1)).sum(0)
    cls=bad[0]+(message+block.attn.out_proj.bias.double()).float()
    cls=cls+block.mlp(block.ln_2(cls))
    return normalize(visual.ln_post(cls)@visual.proj,dim=-1)

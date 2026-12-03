import torch
from torch.nn.functional import linear,normalize

@torch.inference_mode()
def construct(visual,bad,good):
    block=visual.transformer.resblocks[-1];n=bad.shape[1];parts=[]
    for x in [bad,good]:
        z=linear(block.ln_1(x),block.attn.in_proj_weight,block.attn.in_proj_bias)
        parts.append(z.reshape(50,n,3,12,64).permute(2,1,3,0,4).unbind(0))
    permutation=torch.randperm(49,generator=torch.Generator().manual_seed(137)).to(bad.device)
    def decode(ki,vi,kperm=False,vperm=False):
        k=parts[ki][1][:,:,1:];v=parts[vi][2][:,:,1:]
        if kperm:k=k[:,:,permutation]
        if vperm:v=v[:,:,permutation]
        k=torch.cat([parts[0][1][:,:,:1],k],2);v=torch.cat([parts[0][2][:,:,:1],v],2)
        weights=(torch.einsum('bhd,bhjd->bhj',parts[0][0][:,:,0],k)/8).softmax(-1)
        response=torch.einsum('bhj,bhjd->bhd',weights,v).reshape(n,768)
        cls=bad[0]+linear(response,block.attn.out_proj.weight,block.attn.out_proj.bias)
        cls=cls+block.mlp(block.ln_2(cls))
        return normalize(visual.ln_post(cls)@visual.proj,dim=-1)
    features={str(code):decode(code&1,(code>>1)&1) for code in range(4)}
    checks={}
    for code in range(4):
        checks[str(code)]=float((features[str(code)]-decode(code&1,(code>>1)&1,True,True)).abs().max())
    assert max(checks.values())<2e-6,checks
    features['permuted_keys']=decode(1,0,True,False)
    features['permuted_values']=decode(0,1,False,True)
    return features,checks

import torch
from torch.nn.functional import linear,normalize

class Reader:
    def __init__(self,model,source=None):
        self.model=model;self.visual=model.visual;self.states={};self.handles=[]
        previous=self.visual.transformer.resblocks[-2];final=self.visual.transformer.resblocks[-1]
        def attention(module,args,result):self.states['a']=result[0].detach().clone()
        def incoming(module,args):self.states['x']=args[0].detach().clone()
        self.handles=[previous.attn.register_forward_hook(attention),final.register_forward_pre_hook(incoming)]
    def close(self):
        for h in self.handles:h.remove()
    @torch.inference_mode()
    def __call__(self,pixels,verify=False):
        native=normalize(self.model.encode_image(pixels),dim=-1);x=self.states['x'];a=self.states['a']
        block=self.visual.transformer.resblocks[-1];n=len(pixels)
        z=linear(block.ln_1(x),block.attn.in_proj_weight,block.attn.in_proj_bias)
        q,k,v=z.reshape(50,n,3,12,64).permute(2,1,3,0,4).unbind(0)
        def patch_project(p):
            z=linear(block.ln_1(p),block.attn.in_proj_weight,block.attn.in_proj_bias)
            return z.reshape(49,n,3,12,64).permute(2,1,3,0,4).unbind(0)
        _,changed_k,changed_v=patch_project(x[1:]-a[1:])
        bias=self.visual.transformer.resblocks[-2].attn.out_proj.bias
        _,_,bias_v=patch_project(x[1:]-bias)
        def decode(key,value):
            weights=(torch.einsum('bhd,bhjd->bhj',q[:,:,0],key)/8).softmax(-1)
            response=torch.einsum('bhj,bhjd->bhd',weights,value).reshape(n,768)
            cls=x[0]+linear(response,block.attn.out_proj.weight,block.attn.out_proj.bias)
            cls=cls+block.mlp(block.ln_2(cls))
            return normalize(self.visual.ln_post(cls)@self.visual.proj,dim=-1)
        value=torch.cat([v[:,:,:1],changed_v],2);key=torch.cat([k[:,:,:1],changed_k],2)
        features=dict(native=native,remove_values=decode(k,value),remove_keys_values=decode(key,value),remove_bias=decode(k,torch.cat([v[:,:,:1],bias_v],2)))
        checks={}
        if verify:
            checks['native_reconstruction']=float((decode(k,v)-native).abs().max())
            assert checks['native_reconstruction']<1e-6,checks
        observations=dict(value_cosine=(normalize(v[:,:,1:],dim=-1)*normalize(changed_v,dim=-1)).sum(-1).mean((1,2)))
        return features,observations,checks

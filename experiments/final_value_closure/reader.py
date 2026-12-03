import torch
from torch.nn.functional import linear,normalize

class Reader:
    def __init__(self,model,source=None):
        self.model=model;self.visual=model.visual;self.states={};self.handles=[]
        block=self.visual.transformer.resblocks[-1]
        def before(module,args):self.states['x']=args[0].detach().clone()
        def attention(module,args,output):self.states['a']=output[0].detach().clone()
        def after(module,args,output):self.states['y']=output.detach().clone()
        self.handles=[block.register_forward_pre_hook(before),block.attn.register_forward_hook(attention),block.register_forward_hook(after)]
    def close(self):
        for handle in self.handles:handle.remove()
    @torch.inference_mode()
    def __call__(self,pixels,verify=False):
        native=normalize(self.model.encode_image(pixels),dim=-1)
        x=self.states['x'];y=self.states['y'];h=x+self.states['a']
        block=self.visual.transformer.resblocks[-1];n=len(pixels)
        def project(state):
            z=linear(block.ln_1(state),block.attn.in_proj_weight,block.attn.in_proj_bias)
            return z.reshape(50,n,3,12,64).permute(2,1,3,0,4).unbind(0)
        q,k,v=project(x);_,ky,vy=project(y);_,_,vh=project(h)
        weights=(torch.einsum('bhd,bhjd->bhj',q[:,:,0],k)/8).softmax(-1)
        def values(other):return torch.cat([v[:,:,:1],other[:,:,1:]],2)
        def decode(w,content):
            response=torch.einsum('bhj,bhjd->bhd',w,content).reshape(n,768)
            cls=x[0]+linear(response,block.attn.out_proj.weight,block.attn.out_proj.bias)
            cls=cls+block.mlp(block.ln_2(cls))
            return normalize(self.visual.ln_post(cls)@self.visual.proj,dim=-1)
        changed_k=torch.cat([k[:,:,:1],ky[:,:,1:]],2)
        changed_weights=(torch.einsum('bhd,bhjd->bhj',q[:,:,0],changed_k)/8).softmax(-1)
        features=dict(native=native,completed_values=decode(weights,values(vy)),attention_only_values=decode(weights,values(vh)),completed_keys_values=decode(changed_weights,values(vy)))
        checks={}
        if verify:
            checks['native_reconstruction']=float((decode(weights,v)-native).abs().max())
            checks['completed_native_cls']=float((normalize(self.visual.ln_post(y[0])@self.visual.proj,dim=-1)-native).abs().max())
            assert max(checks.values())<1e-6,checks
        observations=dict(value_cosine=torch.stack([(normalize(v[:,:,1:],dim=-1)*normalize(z[:,:,1:],dim=-1)).sum(-1).mean((1,2)) for z in [vh,vy]],1))
        return features,observations,checks

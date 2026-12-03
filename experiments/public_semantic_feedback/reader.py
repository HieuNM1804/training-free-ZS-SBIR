import math,torch
from torch.nn.functional import linear,normalize
from local_evidence import kernel

class Reader:
    def __init__(self,model,source):
        self.model=model;self.visual=model.visual;self.source=source;self.states={};self.hooks=[]
        for index in [10,11]:
            def hook(module,args,i=index):self.states[i]=args[0].detach().clone()
            self.hooks.append(self.visual.transformer.resblocks[index].register_forward_pre_hook(hook))
        self.permutation=torch.randperm(49,generator=torch.Generator().manual_seed(137))
    def close(self):
        for h in self.hooks:h.remove()
    def feedback(self,x,kernel,index):
        block=self.visual.transformer.resblocks[index];a=block.attn
        length,batch,width=x.shape;heads=a.num_heads;dim=width//heads
        def shape(t):return t.permute(1,0,2).reshape(batch,length,heads,dim).permute(0,2,1,3)
        q,k,v=map(shape,linear(block.ln_1(x),a.in_proj_weight,a.in_proj_bias).chunk(3,-1))
        attention=(q@k.transpose(-1,-2)/math.sqrt(dim)).softmax(-1)
        patch=attention[:,:,1:,1:]*kernel[:,None]
        patch=patch/patch.sum(-1,keepdim=True)*(1-attention[:,:,1:,:1])
        edited=torch.cat([attention[:,:,:1],torch.cat([attention[:,:,1:,:1],patch],-1)],2)
        out=(edited@v).permute(2,0,1,3).reshape(length,batch,width)
        hidden=x+linear(out,a.out_proj.weight,a.out_proj.bias)
        hidden=hidden+block.mlp(block.ln_2(hidden))
        for suffix in self.visual.transformer.resblocks[index+1:]:hidden=suffix(hidden)
        return normalize(self.visual.ln_post(hidden[0])@self.visual.proj,dim=-1)
    @torch.inference_mode()
    def __call__(self,pixels,verify=False):
        native=normalize(self.model.encode_image(pixels).float(),dim=-1)
        states=dict(self.states);k,checks,p=kernel(self.visual,states[11],self.source)
        perm=self.permutation.to(k.device);pk=k[:,perm][:,:,perm]
        features=dict(native=native,semantic_feedback=self.feedback(states[10],k,10),
            permuted_semantic_feedback=self.feedback(states[10],pk,10))
        if verify:
            checks['uniform_replay']=float((self.feedback(states[10],torch.ones_like(k),10)-native).abs().max())
            checks['final_row_control']=float((self.feedback(states[11],k,11)-native).abs().max())
            assert max(checks.values())<1e-5,checks
        return features,dict(kernel_mean=k.mean((1,2)),posterior_entropy=-(p*p.clamp_min(1e-30).log()).sum(-1).mean(-1)),checks

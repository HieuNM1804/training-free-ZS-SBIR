import torch
from torch.nn.functional import linear,normalize

class Mediation:
    def __init__(self,model,bank):
        self.model=model;self.bank=bank;self.state=None;self.output=None
        self.block=model.visual.transformer.resblocks[-1]
        self.handle=self.block.register_forward_hook(self.capture)

    def capture(self,module,args,output):
        self.state=args[0];self.output=output

    def encode(self,pixels):
        visual=self.model.visual;b=self.block
        native=normalize(self.model.encode_image(pixels).float(),dim=-1)
        x=self.state;z=b.ln_1(x);t,n,d=z.shape;h=b.attn.num_heads;dh=d//h
        qkv=linear(z,b.attn.in_proj_weight,b.attn.in_proj_bias).reshape(t,n,3,h,dh)
        query=qkv[0,:,0];key=qkv[:,:,1].permute(1,2,0,3);value=qkv[:,:,2].permute(1,2,0,3)
        attention=torch.softmax(torch.einsum('nhd,nhtd->nht',query,key)/dh**.5,-1)
        weighted=(attention[...,None]*value).permute(0,2,1,3).reshape(n,t,d)
        messages=linear(weighted,b.attn.out_proj.weight,None)
        u=x[0]+messages.sum(1)+b.attn.out_proj.bias
        def finish(v):
            v=v+b.mlp(b.ln_2(v))
            return normalize(visual.ln_post(v)@visual.proj,dim=-1)
        replay=finish(u);error=float((replay-native).abs().max());assert error<2e-6,error
        patch=normalize(visual.ln_post(self.output[1:].permute(1,0,2))@visual.proj,dim=-1)
        noun=(native@self.bank.T).argmax(1);relevance=(patch*self.bank[noun,None]).sum(-1)
        low=relevance<relevance.mean(1,keepdim=True);mass=attention[:,:,1:].mean(1)
        low_id=mass.masked_fill(~low,-torch.inf).argmax(1)
        norms=messages[:,1:].norm(dim=-1);rows=torch.arange(n,device=pixels.device)
        target=norms[rows,low_id,None]
        matched=(norms-target).abs().masked_fill(low,torch.inf).argmin(1)
        ids=dict(high_attention=mass.argmax(1),low_relevance=low_id,shifted=(low_id+17)%49,norm_matched=matched)
        outputs=dict(native=native,replay=replay);records={}
        for name,index in ids.items():
            outputs[name]=finish(u-messages[rows,index+1])
            records[name]=dict(index=index.cpu(),attention=mass[rows,index].cpu(),norm=norms[rows,index].cpu())
        # Explicitly zero values at the selected patch in every head.
        v=value.clone();v[rows,:,low_id+1,:]=0
        explicit=(attention[...,None]*v).sum(2).reshape(n,d)
        explicit=x[0]+linear(explicit,b.attn.out_proj.weight,b.attn.out_proj.bias)
        deletion_error=float((finish(explicit)-outputs['low_relevance']).abs().max())
        assert deletion_error<2e-6,deletion_error
        return outputs,records,dict(replay_error=error,deletion_error=deletion_error)

    def close(self):self.handle.remove()

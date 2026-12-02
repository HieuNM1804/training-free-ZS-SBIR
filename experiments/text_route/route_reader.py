"""Decompose EOS value routes without changing attention probabilities."""
import torch
from torch.nn.functional import linear,normalize


class RouteReader:
    def __init__(self,model):
        self.model=model;self.block=model.transformer.resblocks[-1]
        self.handles=[self.block.register_forward_pre_hook(self.capture_input),self.block.attn.register_forward_hook(self.capture_attention)]

    def capture_input(self,module,args):self.input=args[0].detach().clone()
    def capture_attention(self,module,args,output):self.attention=output[0].detach().clone()

    def decode(self,y):
        return normalize((self.model.ln_final(y+self.block.mlp(self.block.ln_2(y)))@self.model.text_projection).float(),dim=-1)

    @torch.inference_mode()
    def __call__(self,ids,prefix_length):
        native=normalize(self.model.encode_text(ids).float(),dim=-1)
        x=self.input;attn=self.block.attn;B=len(ids);L=x.shape[0];C=x.shape[-1];H=attn.num_heads;D=C//H
        end=ids.argmax(-1);row=torch.arange(B,device=ids.device)
        qkv=linear(self.block.ln_1(x),attn.in_proj_weight,attn.in_proj_bias).permute(1,0,2)
        query,key,value=qkv.chunk(3,-1)
        query=query[row,end].reshape(B,H,D)
        key=key.reshape(B,L,H,D).permute(0,2,1,3);value=value.reshape(B,L,H,D).permute(0,2,1,3)
        pos=torch.arange(L,device=ids.device)[None,:];visible=pos<=end[:,None]
        weights=((query[:,:,None,:]*key).sum(-1)/D**.5).masked_fill(~visible[:,None],-torch.inf).softmax(-1)
        assert float(weights.masked_select(~visible[:,None].expand_as(weights)).abs().max())==0
        groups=dict(sot=pos.expand(B,-1)==0,template=((pos>0)&(pos<prefix_length))|(pos==end[:,None]-1),noun=(pos>=prefix_length)&(pos<end[:,None]-1),eos_self=pos==end[:,None])
        assert torch.equal(sum(m.int() for m in groups.values()),visible.int())
        messages={name:linear((weights[:,:,:,None]*mask[:,None,:,None]*value).sum(2).reshape(B,C),attn.out_proj.weight) for name,mask in groups.items()}
        original=self.attention[end,row];total=sum(messages.values())+attn.out_proj.bias
        error=float((total-original).abs().max());assert error<3e-6,error
        y=x[end,row]+original;replay=float((self.decode(y)-native).abs().max());assert replay<2e-6,replay
        result=dict(native=native)
        for name,message in messages.items():result['no_'+name+'_value']=self.decode(y-message)
        masses={name:(weights*mask[:,None,:]).sum(-1).mean(-1).cpu() for name,mask in groups.items()}
        return result,dict(attention=error,replay=replay),masses

    def close(self):
        for h in self.handles:h.remove()

"""Concept message restoration into fixed reference residual states."""
import torch
from torch.nn.functional import linear,normalize
from circuits import circuit_indices,constant_image

class Restoration:
    def __init__(self,model,drawing,photo):
        self.model=model;self.block=model.visual.transformer.resblocks[9]
        self.circuits=circuit_indices(model,drawing,photo)
        self.handles=[self.block.mlp.gelu.register_forward_hook(self.activation_hook),self.block.register_forward_hook(self.state_hook)]
        self.references={}
        for name,value in [('white',1.),('gray',.5)]:
            feature=normalize(model.encode_image(constant_image(value)).float(),dim=1)
            self.references[name]=(self.state.clone(),self.activation.clone(),feature.clone())

    def activation_hook(self,module,args,out):self.activation=out.detach()
    def state_hook(self,module,args,out):self.state=out.detach()

    def tail(self,state):
        for block in list(self.model.visual.transformer.resblocks)[10:]:state=block(state)
        return normalize(self.model.visual.ln_post(state[0])@self.model.visual.proj,dim=-1)

    def read(self,pixels,text):
        native=normalize(self.model.encode_image(pixels).float(),dim=1)
        state=self.state.clone();activation=self.activation.clone();batch=len(pixels)
        ids=(native@text.T).topk(16,dim=-1).indices;targets=text[ids.flatten()]
        observed={};error=(self.tail(state)-native).abs().max().item()
        for mode in ('white','gray','necessity','permuted','pooled'):
            reference='gray' if mode=='gray' else 'white'
            hs,acts,feat=self.references[reference]
            names=ids.flatten();names=(names+137)%len(text) if mode=='permuted' else names
            mask=torch.zeros(batch*16,activation.shape[-1],device=pixels.device)
            mask.scatter_(1,self.circuits[names],1)
            delta=(activation-acts).repeat_interleave(16,dim=1)*mask[None]
            delta[0]=0
            if mode=='pooled':delta[1:]=delta[1:].mean(0,keepdim=True)
            change=linear(delta,self.block.mlp.c_proj.weight,None)
            if mode=='necessity':
                final=self.tail(state.repeat_interleave(16,dim=1)-change)
                score=((native.repeat_interleave(16,0)-final)*targets).sum(-1)
            else:
                final=self.tail(hs.expand(-1,batch*16,-1)+change)
                score=((final-feat)*targets).sum(-1)
            observed[mode]=score.reshape(batch,16)
        return ids,observed,native,error

    def close(self):
        for handle in self.handles:handle.remove()

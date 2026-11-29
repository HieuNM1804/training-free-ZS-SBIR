"""Concept-specific neuron ablation, with replay of the frozen visual tail."""
import torch
from torch.nn.functional import linear,normalize

class ConceptDependence:
    def __init__(self,model,drawing,photo,topk=16,count=32):
        self.model=model;self.topk=topk;self.count=count
        self.block=model.visual.transformer.resblocks[9]
        messages=self.block.mlp.c_proj.weight.float().T
        mapped=[]
        for b in list(model.visual.transformer.resblocks)[10:]:
            z=(messages-messages.mean(-1,keepdim=True))*b.ln_1.weight.float()
            d=z.shape[-1]
            mapped.append(z@b.attn.in_proj_weight[2*d:].float().T@b.attn.out_proj.weight.float().T)
        z=sum(mapped);z=(z-z.mean(-1,keepdim=True))*model.visual.ln_post.weight.float()
        decoded=normalize(z@model.visual.proj.float(),dim=1)
        shared=normalize((drawing+photo)/2,dim=1)
        shared=normalize(shared-shared.mean(0),dim=1)
        self.circuits=(shared@decoded.T).topk(count,dim=1).indices
        self.h1=self.block.mlp.gelu.register_forward_hook(self.capture_activation)
        self.h2=self.block.register_forward_hook(self.capture_state)

    def capture_activation(self,module,args,out):self.activation=out.detach()
    def capture_state(self,module,args,out):self.state=out.detach()

    def read(self,x,text,permuted=False):
        native=normalize(self.model.encode_image(x).float(),dim=1)
        self.native_scores=native@text.T
        state=self.state.clone();act=self.activation.clone();n=len(x)
        ids=self.native_scores.topk(self.topk,dim=1).indices
        labels=ids.flatten();selected=self.circuits[(labels+137)%len(text) if permuted else labels]
        target=text[labels]
        state=state.repeat_interleave(self.topk,dim=1)
        act=act.repeat_interleave(self.topk,dim=1)
        mask=torch.zeros(n*self.topk,act.shape[-1],device=x.device,dtype=act.dtype)
        mask.scatter_(1,selected,1)
        altered=state-linear(act*mask[None],self.block.mlp.c_proj.weight,None)
        for b in list(self.model.visual.transformer.resblocks)[10:]:altered=b(altered)
        final=normalize((self.model.visual.ln_post(altered[0])@self.model.visual.proj).float(),dim=1)
        difference=((native.repeat_interleave(self.topk,0)-final)*target).sum(1).reshape(n,self.topk)
        logits=torch.full((n,len(text)),-torch.inf,device=x.device)
        logits.scatter_(1,ids,difference)
        return logits

    def close(self):self.h1.remove();self.h2.remove()

    def verify_empty(self,x,text):
        saved=self.circuits
        self.circuits=saved[:,:0]
        try:
            values=self.read(x,text)
            return values[torch.isfinite(values)].abs().max().item()
        finally:self.circuits=saved

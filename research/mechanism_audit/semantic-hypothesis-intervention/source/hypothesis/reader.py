"""Diagnostic hypothesis-conditioned replay of the frozen final visual block."""
import torch
from torch.nn.functional import normalize

class HypothesisReader:
    def __init__(self,model,blank,topk=16):
        self.model=model;self.topk=topk;self.state=None
        self.block=model.visual.transformer.resblocks[11]
        self.handle=self.block.register_forward_pre_hook(self.capture)
        model.encode_image(blank)
        self.blank=self.state.clone()
        self.inverse=torch.linalg.pinv(model.visual.proj.float())

    def capture(self,module,args):self.state=args[0].detach()

    def tail(self,state):
        out=self.block(state)
        return normalize((self.model.visual.ln_post(out[0])@self.model.visual.proj).float(),dim=1)

    def read(self,x,text):
        native=normalize(self.model.encode_image(x).float(),dim=1)
        state=self.state.clone();batch=len(native)
        ids=(native@text.T).topk(self.topk,dim=1).indices
        targets=text[ids].reshape(-1,text.shape[-1])
        cls=targets@self.inverse
        cls=normalize(cls-cls.mean(-1,keepdim=True),dim=-1)
        center=state[0].float().mean(-1,keepdim=True).repeat_interleave(self.topk,0)
        radius=(state[0].float()-state[0].float().mean(-1,keepdim=True)).norm(dim=-1,keepdim=True).repeat_interleave(self.topk,0)
        hypothesis=(cls*radius+center).to(state.dtype)
        real=state.repeat_interleave(self.topk,dim=1);real[0]=hypothesis
        null=self.blank.expand(-1,batch*self.topk,-1).clone();null[0]=hypothesis
        visual=self.tail(real);absent=self.tail(null)
        values=((visual-absent)*targets).sum(-1).reshape(batch,self.topk)
        raw=(visual*targets).sum(-1).reshape(batch,self.topk)
        logits=torch.full((batch,len(text)),-torch.inf,device=x.device)
        raw_logits=logits.clone();logits.scatter_(1,ids,values);raw_logits.scatter_(1,ids,raw)
        replay=self.tail(state)
        return logits,raw_logits,native,(replay-native).abs().max().item()

    def close(self):self.handle.remove()

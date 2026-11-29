"""Exact block-9 neuron interventions with a cached prefix and frozen tail."""
import torch
from torch.nn.functional import linear,normalize

class CausalEncoder:
    def __init__(self,model,groups=8):
        self.model=model;self.block=model.visual.transformer.resblocks[9]
        count=self.block.mlp.c_proj.weight.shape[1]
        order=torch.randperm(count,generator=torch.Generator().manual_seed(42)).cuda()
        self.groups=order.chunk(groups);self.state=None;self.activation=None
        self.h1=self.block.mlp.gelu.register_forward_hook(self.capture_activation)
        self.h2=self.block.register_forward_hook(self.capture_state)

    def capture_activation(self,module,args,out):self.activation=out.detach()
    def capture_state(self,module,args,out):self.state=out.detach()

    def __call__(self,x):
        native=normalize(self.model.encode_image(x).float(),dim=1)
        state=self.state;activation=self.activation
        result=[native]
        for indices in self.groups:
            contribution=linear(activation[:,:,indices],self.block.mlp.c_proj.weight[:,indices],None)
            altered=state-contribution
            for block in list(self.model.visual.transformer.resblocks)[10:]:altered=block(altered)
            pooled=self.model.visual.ln_post(altered[0])@self.model.visual.proj
            result.append(normalize(pooled.float(),dim=1))
        return torch.stack(result,dim=1)

    def verify(self,x):
        cached=self(x)[:,1]
        indices=self.groups[0]
        def remove(module,args,out):
            z=out.clone();z[:,:,indices]=0;return z
        h=self.block.mlp.gelu.register_forward_hook(remove)
        try:exact=normalize(self.model.encode_image(x).float(),dim=1)
        finally:h.remove()
        return (cached-exact).abs().max().item()

    def close(self):self.h1.remove();self.h2.remove()

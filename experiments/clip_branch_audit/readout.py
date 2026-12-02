"""Observe native last-block components without editing model parameters."""
import torch
from torch.nn.functional import normalize

class LastBlockReadout:
    names=('residual','attention','residual_attention','mlp','native')

    def __init__(self,model):
        self.model=model;self.incoming=None
        self.handle=model.visual.transformer.resblocks[-1].register_forward_pre_hook(self.capture)

    def capture(self,module,args):self.incoming=args[0].detach()

    @torch.inference_mode()
    def __call__(self,pixels):
        reference=normalize(self.model.encode_image(pixels).float(),dim=-1)
        visual=self.model.visual;block=visual.transformer.resblocks[-1]
        residual=self.incoming
        attention=block.attention(block.ln_1(residual))
        intermediate=residual+attention
        mlp=block.mlp(block.ln_2(intermediate))
        components=dict(residual=residual,attention=attention,residual_attention=intermediate,
            mlp=mlp,native=intermediate+mlp)
        features={};statistics={}
        for name,hidden in components.items():
            projected=normalize((visual.ln_post(hidden.permute(1,0,2))@visual.proj).float(),dim=-1)
            features[name]=projected[:,0]
            patches=projected[:,1:];n=patches.shape[1]
            pair=(patches@patches.transpose(1,2)).sum((1,2))
            statistics[name]=torch.stack([(pair-n)/(n*(n-1)),
                (patches*projected[:,:1]).sum(-1).mean(-1),
                hidden[1:].norm(dim=-1).mean(0),hidden[0].norm(dim=-1)],dim=1)
        error=float((features['native']-reference).abs().max());assert error<2e-6,error
        return features,statistics,error

    def close(self):self.handle.remove()

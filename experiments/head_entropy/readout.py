"""Fixed half-head CLS readout; head selection uses this sketch's attention only."""
import torch
from torch.nn.functional import linear,normalize

class EntropyReadout:
    def __init__(self,model):
        self.model=model;self.tokens=None
        self.hook=model.visual.transformer.resblocks[-1].register_forward_pre_hook(self.capture)

    def capture(self,module,args):self.tokens=args[0].detach()

    @torch.inference_mode()
    def __call__(self,pixels):
        visual=self.model.visual;b=visual.transformer.resblocks[-1]
        native=normalize(self.model.encode_image(pixels).float(),dim=-1)
        x=self.tokens;n,batch,width=x.shape;heads=b.attn.num_heads;d=width//heads
        assert heads==12 and n==50
        q,k,v=linear(b.ln_1(x),b.attn.in_proj_weight,b.attn.in_proj_bias).chunk(3,-1)
        q,k,v=[t.reshape(n,batch,heads,d).permute(1,2,0,3) for t in [q,k,v]]
        weights=((q[:,:,0:1]*d**-0.5)@k.transpose(-1,-2)).softmax(-1).squeeze(2)
        spatial=weights[:,:,1:];spatial=spatial/spatial.sum(-1,keepdim=True)
        entropy=-(spatial*spatial.clamp_min(1e-30).log()).sum(-1)
        order=entropy.argsort(dim=-1,stable=True)
        contributions=(weights[:,:,:,None]*v).sum(2)
        outputs={'native_cls':native};statistics={}
        mean=pixels.new_tensor([.48145466,.4578275,.40821073])[None,:,None,None]
        std=pixels.new_tensor([.26862954,.26130258,.27577711])[None,:,None,None]
        ink=((pixels*std+mean).mean(1)<0.95).float()
        ink=ink.unfold(1,32,32).unfold(2,32,32).mean((-1,-2)).reshape(batch,49)
        foreground=(spatial*ink[:,None,:]).sum(-1)
        for name,indices in [('all_heads',order),('low_entropy',order[:,:6]),('high_entropy',order[:,6:])]:
            gates=torch.zeros_like(entropy).scatter(1,indices,heads/indices.shape[1])
            attended=linear((contributions*gates[:,:,None]).reshape(batch,width),b.attn.out_proj.weight,b.attn.out_proj.bias)
            hidden=x[0]+attended;hidden=hidden+b.mlp(b.ln_2(hidden))
            feature=normalize((visual.ln_post(hidden)@visual.proj).float(),dim=-1)
            if name=='all_heads':assert torch.allclose(feature,native,atol=2e-6,rtol=2e-5)
            else:outputs[name]=feature
            statistics[name]=torch.stack([entropy.gather(1,indices).mean(1),foreground.gather(1,indices).mean(1)],-1)
        return outputs,statistics

    def close(self):self.hook.remove()

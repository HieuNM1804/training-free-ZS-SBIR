"""Rank last-block heads by frozen public-text alignment of their CLS readouts."""
from pathlib import Path
import torch
from torch.nn.functional import linear,normalize

class SemanticReadout:
    def __init__(self,model):
        self.model=model;self.tokens=None
        self.hook=model.visual.transformer.resblocks[-1].register_forward_pre_hook(self.capture)
        path=Path('/kaggle/working/clip-rank/baseline-k8-sum-branch/package/constants.pt')
        self.constants=torch.load(path,map_location='cuda',weights_only=True)

    def capture(self,module,args):self.tokens=args[0].detach()

    def scores(self,features):
        c=self.constants;q=normalize(features.double(),dim=-1)
        q=normalize(q-(q@c['domain'])@c['domain'].T,dim=-1)
        q=normalize(q-(q@c['common'])@c['common'].T,dim=-1)
        q=normalize((q@c['input_basis'])*c['input_scale'],dim=-1)
        return q@c['atoms'].T

    @torch.inference_mode()
    def __call__(self,pixels):
        visual=self.model.visual;b=visual.transformer.resblocks[-1]
        native=normalize(self.model.encode_image(pixels).float(),dim=-1)
        x=self.tokens;n,batch,width=x.shape;heads=b.attn.num_heads;d=width//heads
        q,k,v=linear(b.ln_1(x),b.attn.in_proj_weight,b.attn.in_proj_bias).chunk(3,-1)
        q,k,v=[t.reshape(n,batch,heads,d).permute(1,2,0,3) for t in [q,k,v]]
        weights=((q[:,:,0:1]*d**-0.5)@k.transpose(-1,-2)).softmax(-1).squeeze(2)
        contribution=(weights[:,:,:,None]*v).sum(2)
        head_parts=[]
        for h in range(heads):
            head_parts.append(linear(contribution[:,h],b.attn.out_proj.weight[:,h*d:(h+1)*d],None))
        head_parts=torch.stack(head_parts,1)
        alone=x[0][:,None]+heads*head_parts+b.attn.out_proj.bias
        alone=alone+b.mlp(b.ln_2(alone))
        alone=normalize((visual.ln_post(alone)@visual.proj).float(),dim=-1)
        native_ids=self.scores(native).topk(8,dim=-1).indices
        evidence=self.scores(alone).gather(2,native_ids[:,None,:].expand(-1,heads,-1)).mean(-1)
        order=evidence.argsort(dim=-1,stable=True)
        outputs={'native_cls':native};statistics={}
        for name,ids in [('all_heads',order),('high_semantic',order[:,6:]),('low_semantic',order[:,:6])]:
            gate=torch.zeros_like(evidence).scatter(1,ids,heads/ids.shape[1]).float()
            hidden=x[0]+(head_parts*gate[:,:,None]).sum(1)+b.attn.out_proj.bias
            hidden=hidden+b.mlp(b.ln_2(hidden))
            feature=normalize((visual.ln_post(hidden)@visual.proj).float(),dim=-1)
            if name=='all_heads':assert torch.allclose(feature,native,atol=2e-6,rtol=2e-5)
            else:outputs[name]=feature
            statistics[name]=evidence.gather(1,ids).mean(1)[:,None]
        return outputs,statistics

    def close(self):self.hook.remove()

"""SCLIP correlative patch features pooled by native CLS attention."""
import torch
from torch.nn.functional import linear,normalize

class CorrelativeReadout:
    def __init__(self,model):
        self.model=model;self.tokens=None
        self.hook=model.visual.transformer.resblocks[-1].register_forward_pre_hook(self.capture)

    def capture(self,module,args):self.tokens=args[0].detach()

    @torch.inference_mode()
    def __call__(self,pixels):
        v=self.model.visual;b=v.transformer.resblocks[-1]
        reference=normalize(self.model.encode_image(pixels).float(),dim=-1)
        x=self.tokens;n,batch,width=x.shape;heads=b.attn.num_heads;d=width//heads
        q,k,value=linear(b.ln_1(x),b.attn.in_proj_weight,b.attn.in_proj_bias).chunk(3,-1)
        q,k,value=[t.contiguous().view(n,batch*heads,d).transpose(0,1) for t in [q,k,value]]
        native=(torch.bmm(q*d**-0.5,k.transpose(1,2))).softmax(-1)
        correlation=(torch.bmm(q,q.transpose(1,2))*d**-0.5).softmax(-1)+(torch.bmm(k,k.transpose(1,2))*d**-0.5).softmax(-1)
        cls_weights=native.view(batch,heads,n,n).mean(1)[:,0,1:]
        cls_weights=cls_weights/cls_weights.sum(-1,keepdim=True)
        outputs={'native_cls':reference};diagnostics={}
        for name,weights in [('native_pool',native),('correlative_pool',correlation)]:
            attended=torch.bmm(weights,value).transpose(0,1).contiguous().view(n,batch,width)
            hidden=x+b.attn.out_proj(attended)
            hidden=hidden+b.mlp(b.ln_2(hidden))
            tokens=normalize((v.ln_post(hidden.permute(1,0,2))@v.proj).float(),dim=-1)
            if name=='native_pool':
                error=float((tokens[:,0]-reference).abs().max());assert error<2e-6,error
            patches=tokens[:,1:]
            outputs[name]=normalize((cls_weights[:,:,None]*patches).sum(1),dim=-1)
            count=patches.shape[1]
            diagnostics[name]=((patches@patches.transpose(1,2)).sum((1,2))-count)/(count*(count-1))
        assert all(torch.isfinite(t).all() for t in outputs.values())
        return outputs,diagnostics

    def close(self):self.hook.remove()

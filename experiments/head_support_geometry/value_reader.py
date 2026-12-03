import math,torch
from torch.nn.functional import linear
from base_reader import Reader as BaseReader

class Reader(BaseReader):
    @torch.inference_mode()
    def score(self,pixels,text):
        d,error=self.extract(pixels);a=self.block.attn;v=self.visual
        logits=d['native'].double()@text.double().T;winner=logits.argmax(-1)
        attention=(d['query'][:,:,None]@d['keys'].transpose(-1,-2)).squeeze(-2).div(math.sqrt(d['query'].shape[-1])).softmax(-1)
        mass=1-d['self_mass']
        fixed=d['cls']+linear((d['self_mass']*d['self_value']).flatten(1),a.out_proj.weight,a.out_proj.bias)
        pooled=(mass*(attention.unsqueeze(-2)@d['values']).squeeze(-2)).flatten(1)
        hidden=fixed+linear(pooled,a.out_proj.weight,None)
        message=self.block.mlp(self.block.ln_2(hidden));z=hidden+message
        sigma=(z.var(-1,unbiased=False,keepdim=True)+v.ln_post.eps).sqrt()
        projected=text.float()@v.proj.T
        w=projected[None]*v.ln_post.weight[None,None]/sigma[:,None]
        w=w-w.mean(-1,keepdim=True)
        pull=(w@a.out_proj.weight).reshape(len(z),len(text),a.num_heads,-1)
        responses=torch.einsum('bhnd,bchd->bhnc',d['values'],pull)*mass[:,:,:,None]
        constant=torch.einsum('bd,bcd->bc',fixed+message,w)+(projected*v.ln_post.bias).sum(-1)
        reference=responses.gather(3,winner[:,None,None,None].expand(-1,a.num_heads,49,1))
        response=responses-reference;constant=constant-constant.gather(1,winner[:,None])
        bound=constant+response.max(2).values.sum(1)
        shared=constant+response.sum(1).max(1).values
        raw=v.ln_post(z)@v.proj;actual=raw@text.float().T;actual=actual-actual.gather(1,winner[:,None])
        reconstructed=constant+(attention[:,:,:,None]*response).sum((1,2))
        checks=dict(native_replay=error,affine_reconstruction=float((actual-reconstructed).abs().max()),
            self_bound=float(bound.gather(1,winner[:,None]).abs().max()))
        assert max(checks.values())<2e-5,checks
        assert (bound>=actual-2e-5).all() and (bound>=shared-2e-5).all()
        return dict(native=d['native'],logits=logits.float(),winner=winner,bound=bound,shared=shared,margin=actual,head_ids=response.argmax(2).permute(0,2,1)),checks

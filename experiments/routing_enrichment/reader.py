import math,torch
from torch.nn.functional import linear
from base_reader import Reader as BaseReader
from null_math import moments,verify

class Reader(BaseReader):
    @torch.inference_mode()
    def score(self,pixels,text,check=False):
        d,replay=self.extract(pixels);a=self.block.attn;v=self.visual
        alpha=(d['query'][:,:,None]@d['keys'].transpose(-1,-2)).squeeze(-2).div(math.sqrt(d['query'].shape[-1])).softmax(-1)
        mass=1-d['self_mass']
        fixed=d['cls']+linear((d['self_mass']*d['self_value']).flatten(1),a.out_proj.weight,a.out_proj.bias)
        pooled=(mass*(alpha.unsqueeze(-2)@d['values']).squeeze(-2)).flatten(1)
        h=fixed+linear(pooled,a.out_proj.weight,None)
        message=self.block.mlp(self.block.ln_2(h));z=h+message
        sigma=(z.var(-1,unbiased=False,keepdim=True)+v.ln_post.eps).sqrt()
        directions=text.double()-text.double().mean(0)
        projected=directions@v.proj.double().T
        w=projected[None]*v.ln_post.weight.double()[None,None]/sigma.double()[:,None]
        w=w-w.mean(-1,keepdim=True)
        pull=(w@a.out_proj.weight.double()).reshape(len(z),len(text),a.num_heads,-1)
        response=torch.einsum('bhnd,bchd->bhnc',d['values'].double(),pull)*mass.double()[:,:,:,None]
        constant=torch.einsum('bd,bcd->bc',(fixed+message).double(),w)+(projected*v.ln_post.bias.double()).sum(-1)
        actual=(v.ln_post(z)@v.proj).double()@directions.T
        reconstructed=constant+(alpha.double()[:,:,:,None]*response).sum((1,2))
        errors=dict(native_replay=replay,affine=float((actual-reconstructed).abs().max()))
        assert errors['affine']<2e-5,errors
        if check:errors.update(verify(alpha,response))
        scores=moments(alpha,response)
        scores['logits']=d['native'].double()@text.double().T
        scores['native']=d['native']
        return scores,errors

import math,torch
from torch.nn.functional import linear
from base_reader import Reader as BaseReader

class Reader(BaseReader):
    @torch.inference_mode()
    def components(self,pixels,directions,take):
        data,error=self.extract(pixels)
        if not len(take):return data['native'],None,dict(native_replay=error)
        d={k:v[take] for k,v in data.items()};a=self.block.attn;v=self.visual
        alpha=(d['query'][:,:,None]@d['keys'].transpose(-1,-2)).squeeze(-2).div(math.sqrt(d['query'].shape[-1])).softmax(-1)
        mass=1-d['self_mass']
        fixed=d['cls']+linear((d['self_mass']*d['self_value']).flatten(1),a.out_proj.weight,a.out_proj.bias)
        pooled=(mass*(alpha.unsqueeze(-2)@d['values']).squeeze(-2)).flatten(1)
        h=fixed+linear(pooled,a.out_proj.weight,None);message=self.block.mlp(self.block.ln_2(h));z=h+message
        sigma=(z.var(-1,unbiased=False,keepdim=True)+v.ln_post.eps).sqrt()
        projected=directions.double()@v.proj.double().T
        w=projected*v.ln_post.weight.double()/sigma.double()[:,None];w=w-w.mean(-1,keepdim=True)
        constant=((fixed+message).double()[:,None]*w).sum(-1)+(projected*v.ln_post.bias.double()).sum(-1)
        pull=(w@a.out_proj.weight.double()).reshape(len(z),2,a.num_heads,-1)
        response=torch.einsum('bhnd,bchd->bchn',d['values'].double(),pull)*mass.double()[:,None]
        actual=torch.einsum('bd,bcd->bc',(v.ln_post(z)@v.proj).double(),directions.double())
        reconstructed=constant+(alpha.double()[:,None]*response).sum((-1,-2))
        error_affine=float((actual-reconstructed).abs().max());assert error_affine<2e-5
        return data['native'],dict(response=response,constant=constant,log_prior=alpha.double().log(),actual=actual),dict(native_replay=error,affine=error_affine)

"""Exact simplex certificate for a frozen final readout; finite nonlinear controls."""
import math,torch
from torch.nn.functional import linear,normalize
from base_reader import Reader as BaseReader

class Reader(BaseReader):
    @torch.inference_mode()
    def read(self,pixels,direction):
        d,replay=self.extract(pixels);a=self.block.attn;v=self.visual
        attention=((d['query'][:,:,None]@d['keys'].transpose(-1,-2))/math.sqrt(d['query'].shape[-1])).squeeze(-2).softmax(-1)
        mass=1-d['self_mass'];self_part=(d['self_mass']*d['self_value']).flatten(1)
        fixed=d['cls']+linear(self_part,a.out_proj.weight,a.out_proj.bias)
        def aggregate(alpha):
            return linear((mass*(alpha.unsqueeze(-2)@d['values']).squeeze(-2)).flatten(1),a.out_proj.weight,None)
        h=fixed+aggregate(attention);mlp=self.block.mlp(self.block.ln_2(h));z=h+mlp
        sigma=(z.var(-1,unbiased=False,keepdim=True)+v.ln_post.eps).sqrt()
        gamma=v.ln_post.weight;beta=v.ln_post.bias
        raw=v.ln_post(z)@v.proj
        def full(alpha):
            u=fixed+aggregate(alpha);u=u+self.block.mlp(self.block.ln_2(u))
            return normalize(v.ln_post(u)@v.proj,dim=-1)
        def frozen(alpha):
            u=fixed+aggregate(alpha)+mlp
            return ((u-u.mean(-1,keepdim=True))/sigma*gamma+beta)@v.proj
        w=(direction@v.proj.T)*gamma/sigma;w=w-w.mean(-1,keepdim=True)
        pull=(w@a.out_proj.weight).reshape(len(z),a.num_heads,-1)
        responses=torch.einsum('bhnd,bhd->bhn',d['values'],pull)*mass
        constant=((fixed+mlp)*w).sum(-1)+(beta*(direction@v.proj.T)).sum(-1)
        head_ids=responses.argmax(-1);shared_ids=responses.sum(1).argmax(-1)
        head=torch.zeros_like(attention).scatter_(2,head_ids[:,:,None],1.)
        shared=torch.zeros_like(attention).scatter_(2,shared_ids[:,None,None].expand(-1,a.num_heads,1),1.)
        native_margin=(raw*direction).sum(-1);bound=constant+responses.max(-1).values.sum(-1)
        coherent_bound=constant+responses.sum(1).max(-1).values
        frozen_head=frozen(head);frozen_shared=frozen(shared)
        errors=dict(replay=replay,native_margin=float((constant+(attention*responses).sum((1,2))-native_margin).abs().max()),
            head_bound=float(((frozen_head*direction).sum(-1)-bound).abs().max()),
            shared_bound=float(((frozen_shared*direction).sum(-1)-coherent_bound).abs().max()))
        assert max(errors.values())<2e-5,errors
        assert (bound>=native_margin-2e-5).all() and (bound>=coherent_bound-2e-5).all()
        features=dict(native=d['native'],head_oracle=full(head),shared_oracle=full(shared))
        obs=dict(native_margin=native_margin,bound=bound,shared_bound=coherent_bound,head_ids=head_ids,shared_ids=shared_ids,
            frozen_head_cosine=(normalize(frozen_head,dim=-1)*direction).sum(-1),
            head_cosine=(features['head_oracle']*direction).sum(-1),shared_cosine=(features['shared_oracle']*direction).sum(-1))
        return features,obs,errors

"""Unsummed native neuron/value routes; no learned lens or gradients."""
import math,torch
from torch.nn.functional import linear,normalize


def center(x):return x-x.mean(-1,keepdim=True)


class Reader:
    def __init__(self,model):
        self.model=model;self.v=model.visual
        self.previous=self.v.transformer.resblocks[-2];self.last=self.v.transformer.resblocks[-1]
        self.handles=[self.previous.mlp.gelu.register_forward_hook(self.capture_activation),
                      self.last.register_forward_pre_hook(self.capture_incoming),
                      self.v.ln_post.register_forward_pre_hook(self.capture_final),
                      self.last.attn.register_forward_hook(self.capture_attention)]
        a=self.last.attn;self.width=a.embed_dim;self.heads=a.num_heads;self.dim=self.width//self.heads
        w=self.previous.mlp.c_proj.weight.T.detach();self.directions=self.build(w)
        self.gauge_error=float((self.build(w+.125)-self.directions).abs().max());assert self.gauge_error<2e-6

    def build(self,w):
        a=self.last.attn;x=center(w)*self.last.ln_1.weight;rows=[]
        for h in range(self.heads):
            lo=h*self.dim;hi=(h+1)*self.dim
            value=linear(x,a.in_proj_weight[2*self.width+lo:2*self.width+hi],None)
            out=linear(value,a.out_proj.weight[:,lo:hi],None)
            rows.append((center(out)*self.v.ln_post.weight)@self.v.proj)
        return torch.stack(rows)

    def capture_activation(self,m,a,o):self.activation=o.detach()
    def capture_incoming(self,m,a):self.incoming=a[0].detach()
    def capture_final(self,m,a):self.final=a[0].detach()
    def capture_attention(self,m,a,o):self.attended=o[0].detach()
    def close(self):
        for h in self.handles:h.remove()

    @torch.inference_mode()
    def __call__(self,pixels):
        raw=self.model.encode_image(pixels).float();native=normalize(raw,dim=-1)
        incoming=self.incoming;act=self.activation;length,batch,width=incoming.shape;a=self.last.attn
        def shape(z):return z.permute(1,0,2).reshape(batch,length,self.heads,self.dim).permute(0,2,1,3)
        q,k,v=map(shape,linear(self.last.ln_1(incoming),a.in_proj_weight,a.in_proj_bias).chunk(3,-1))
        alpha=(q[:,:,:1]@k.transpose(-1,-2)/math.sqrt(self.dim)).softmax(-1).squeeze(2)
        rec=linear((alpha[:,:,:,None]*v).sum(2).reshape(batch,width),a.out_proj.weight,a.out_proj.bias)
        attention_error=float((rec-self.attended[0]).abs().max());assert attention_error<2e-5
        scale=(incoming.var(-1,unbiased=False)+self.last.ln_1.eps).sqrt().T
        final_scale=(self.final.var(-1,unbiased=False)+self.v.ln_post.eps).sqrt()
        denominator=final_scale*raw.norm(dim=-1)
        coefficients=torch.einsum('bhi,bim->bhm',alpha/scale[:,None,:],act.permute(1,0,2))/denominator[:,None,None]
        total=torch.einsum('bhm,hmd->bd',coefficients,self.directions)
        message=linear(act,self.previous.mlp.c_proj.weight,None)
        normalized=center(message)*self.last.ln_1.weight/scale.T[:,:,None]
        value=shape(linear(normalized,a.in_proj_weight[2*width:],None))
        pooled=(alpha[:,:,:,None]*value).sum(2).reshape(batch,width)
        direct=linear(pooled,a.out_proj.weight,None)
        direct=(center(direct)*self.v.ln_post.weight)@self.v.proj/denominator[:,None]
        path_error=float((direct-total).abs().max());assert path_error<1e-5
        return dict(native=native,coefficients=coefficients,total=total),dict(attention_reconstruction=attention_error,path_reconstruction=path_error,channel_shift=self.gauge_error)


@torch.inference_mode()
def profile(coefficients,directions,text):
    content=(text@directions.flatten(0,1).T).reshape(len(text),*directions.shape[:2])
    return (coefficients*content).sum(1)


def cosine(a,b):return (normalize(a.double(),dim=-1)*normalize(b.double(),dim=-1)).sum(-1)


@torch.inference_mode()
def pair_scores(qcoef,gcoef,qtotal,gtotal,directions,source_text,target_text,permutation):
    left=profile(qcoef,directions,source_text);right=profile(gcoef,directions,target_text)
    return dict(neuron_text=cosine(left,right),permuted_neurons=cosine(left,right[:,permutation]),
                coefficients_only=cosine(qcoef.flatten(1),gcoef.flatten(1)),collapsed_path=cosine(qtotal,gtotal)),left,right

"""Finite Query-Key / Value interventions on a single image's native MLP message."""
import math,torch
from torch.nn.functional import linear,normalize


def center(x):return x-x.mean(-1,keepdim=True)
def rms(x):return x.square().mean(-1,keepdim=True).sqrt()


class Reader:
    names=('native','remove_mlp_from_qk','remove_mlp_from_v','remove_mlp_from_qkv',
           'remove_mlp_from_qk_rms','remove_mlp_from_qk_refreshed_ln')
    axes=('native_entropy','removed_qk_entropy','matched_qk_entropy','refreshed_qk_entropy',
          'native_self_mass','removed_qk_self_mass','qk_total_variation','matched_total_variation',
          'qk_logit_rms_ratio','rms_multiplier','zero_rms_fallback','normalized_message_relative_norm')

    def __init__(self,model):
        self.model=model;self.visual=model.visual;self.previous=self.visual.transformer.resblocks[-2];self.last=self.visual.transformer.resblocks[-1]
        self.handles=[self.previous.mlp.register_forward_hook(self.capture_message),self.last.register_forward_pre_hook(self.capture_incoming)]

    def capture_message(self,m,a,o):self.message=o.detach()-self.previous.mlp.c_proj.bias
    def capture_incoming(self,m,a):self.incoming=a[0].detach()
    def close(self):
        for h in self.handles:h.remove()

    def extract(self,pixels):
        native=normalize(self.model.encode_image(pixels).float(),dim=-1)
        x=self.incoming;m=self.message;block=self.last;a=block.attn;length,batch,width=x.shape;heads=a.num_heads;dim=width//heads
        y=block.ln_1(x);scale=(x.var(-1,unbiased=False,keepdim=True)+block.ln_1.eps).sqrt()
        delta=center(m)*block.ln_1.weight/scale;removed=y-delta;refreshed=block.ln_1(x-m)
        def shape(z):return z.permute(1,0,2).reshape(batch,length,heads,dim).permute(0,2,1,3)
        def qkv(z):return tuple(map(shape,linear(z,a.in_proj_weight,a.in_proj_bias).chunk(3,-1)))
        q,k,v=qkv(y);qr,kr,vr=qkv(removed);qf,kf,_=qkv(refreshed)
        logits=lambda q,k:(q[:,:,:1]@k.transpose(-1,-2)/math.sqrt(dim)).squeeze(2)
        ln=logits(q,k);lr=logits(qr,kr);lf=logits(qf,kf);rn=rms(center(ln));rr=rms(center(lr));fallback=rr==0
        multiplier=rn/torch.where(fallback,torch.ones_like(rr),rr)
        lm=torch.where(fallback,ln,center(lr)*multiplier)
        pn,pr,pm,pf=[z.softmax(-1) for z in [ln,lr,lm,lf]]
        conditions=dict(native=(pn,v),remove_mlp_from_qk=(pr,v),remove_mlp_from_v=(pn,vr),
            remove_mlp_from_qkv=(pr,vr),remove_mlp_from_qk_rms=(pm,v),remove_mlp_from_qk_refreshed_ln=(pf,v))
        features={}
        for name,(attention,values) in conditions.items():
            pooled=(attention.unsqueeze(-2)@values).squeeze(-2).reshape(batch,width)
            hidden=x[0]+linear(pooled,a.out_proj.weight,a.out_proj.bias)
            hidden=hidden+block.mlp(block.ln_2(hidden))
            features[name]=normalize((self.visual.ln_post(hidden)@self.visual.proj).float(),dim=-1)
        errors=dict(native_final_replay=float((features['native']-native).abs().max()),
            rms_match_relative=float(((rms(center(lm))-rn).abs()/rn.clamp_min(1e-12)).max()))
        assert errors['native_final_replay']<3e-6 and errors['rms_match_relative']<3e-6,errors
        features['native']=native
        entropy=lambda p:-(p*p.clamp_min(1e-30).log()).sum(-1)
        rel=(delta.norm(dim=-1)/y.norm(dim=-1).clamp_min(1e-12)).mean(0)[:,None].expand(batch,heads)
        stats=torch.stack([entropy(pn),entropy(pr),entropy(pm),entropy(pf),pn[:,:,0],pr[:,:,0],
            .5*(pn-pr).abs().sum(-1),.5*(pn-pm).abs().sum(-1),(rr/rn.clamp_min(1e-12)).squeeze(-1),
            multiplier.squeeze(-1),fallback.squeeze(-1).float(),rel],-1)
        self.fixture=(x[:,:1].detach(),m[:,:1].detach(),scale[:,:1].detach())
        return features,stats,errors

    def algebra(self):
        x,m,s=[t.double() for t in self.fixture];gamma=self.last.ln_1.weight.double();beta=self.last.ln_1.bias.double()
        direct=center(x-m)*gamma/s+beta;subtracted=(center(x)*gamma/s+beta)-center(m)*gamma/s
        shifted=(center(x)*gamma/s+beta)-center(m+.125)*gamma/s
        errors=dict(message_identity=float((direct-subtracted).abs().max()),channel_shift=float((shifted-subtracted).abs().max()))
        assert max(errors.values())<1e-10,errors
        return errors

    @torch.inference_mode()
    def __call__(self,pixels,verify=False):
        features,stats,errors=self.extract(pixels)
        if verify:
            errors.update(self.algebra());rev,_,_=self.extract(pixels.flip(0));single,_,_=self.extract(pixels[:1])
            errors['feature_order']=max(float((v-rev[k].flip(0)).abs().max()) for k,v in features.items())
            errors['feature_singleton']=max(float((v[:1]-single[k]).abs().max()) for k,v in features.items())
            assert errors['feature_order']<1e-5 and errors['feature_singleton']<1e-5,errors
        return features,stats,errors

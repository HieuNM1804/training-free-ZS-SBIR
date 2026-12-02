"""Fixed white reference around the first visual LayerNorm."""
import torch
from torch.nn.functional import normalize


class StemReader:
    def __init__(self,model):
        self.model=model;self.v=model.visual;self.statistics=[]
        self.handle=self.v.ln_pre.register_forward_pre_hook(self.capture)

    def capture(self,module,args):self.input=args[0].detach().clone()

    def suffix(self,tokens):
        x=self.v.transformer(tokens.permute(1,0,2))[0]
        return normalize((self.v.ln_post(x)@self.v.proj).float(),dim=-1)

    @torch.inference_mode()
    def set_white(self,pixels):
        self.model.encode_image(pixels)
        self.reference=self.input[:1].clone()
        self.position=self.v.positional_embedding[1:][None]
        self.blank_stem=self.reference[:,1:]-self.position
        self.white_ln=self.v.ln_pre(self.reference).clone()
        self.position_ln=self.v.ln_pre(self.position).clone()
        white_centered=self.reference[:,1:]-self.blank_stem
        assert float((white_centered-self.position).abs().max())<2e-6

    @torch.inference_mode()
    def __call__(self,pixels):
        native=normalize(self.model.encode_image(pixels).float(),dim=-1)
        initial=self.input.clone();original_ln=self.v.ln_pre(initial)
        replay=float((self.suffix(original_ln)-native).abs().max());assert replay==0.,replay
        before=initial.clone();before[:,1:]-=self.blank_stem
        after=original_ln.clone();after[:,1:]=after[:,1:]-self.white_ln[:,1:]+self.position_ln
        output=dict(native=native,before_ln=self.suffix(self.v.ln_pre(before)),after_ln=self.suffix(after))
        a=(initial[:,1:]-self.reference[:,1:]).double().norm(dim=-1)
        b=(original_ln[:,1:]-self.white_ln[:,1:]).double().norm(dim=-1)
        mean=pixels.new_tensor([.48145466,.4578275,.40821073])[None,:,None,None]
        std=pixels.new_tensor([.26862954,.26130258,.27577711])[None,:,None,None]
        raw=pixels*std+mean
        occupied=raw.unfold(2,32,32).unfold(3,32,32).amin((1,4,5)).flatten(1)<254.5/255
        self.statistics.append(torch.stack([a.mean(-1),b.mean(-1),occupied.double().mean(-1)],-1).cpu())
        return output,dict(native_replay=replay,cls_preserved=float((after[:,0]-original_ln[:,0]).abs().max()))

    def close(self):self.handle.remove()

"""Separate shared patch content and variation at the final readout."""
import torch
from torch.nn.functional import normalize


class CommonReader:
    def __init__(self,model):
        self.model=model;self.v=model.visual;self.block=self.v.transformer.resblocks[-1]
        self.handle=self.block.register_forward_pre_hook(self.capture)
        self.white=None

    def capture(self,module,args):self.incoming=args[0].detach().clone()

    def project(self,tokens):
        return normalize((self.v.ln_post(tokens[0])@self.v.proj).float(),dim=-1)

    @torch.inference_mode()
    def set_white(self,pixels):
        self.model.encode_image(pixels)
        self.white=self.incoming[1:,:1].mean(0,keepdim=True).clone()

    @torch.inference_mode()
    def __call__(self,pixels):
        native=normalize(self.model.encode_image(pixels).float(),dim=-1)
        state=self.incoming.clone();patches=state[1:];mean=patches.mean(0,keepdim=True)
        contrast=patches-mean
        reconstruction=float((mean+contrast-patches).abs().max());assert reconstruction<1e-5
        original=self.block(state)
        replay=float((self.project(original)-native).abs().max());assert replay<2e-6
        changed=original.clone();changed[1:]=0
        assert torch.equal(self.project(changed),self.project(original))
        output=dict(native=native)
        variants=dict(mean_only=mean.expand_as(patches),zero_mean=contrast,white_mean=contrast+self.white)
        for name,value in variants.items():
            modified=state.clone();modified[1:]=value
            output[name]=self.project(self.block(modified))
        return output,dict(patch_reconstruction=reconstruction,native_replay=replay,final_patch_output_invariance=0.)

    def close(self):self.handle.remove()

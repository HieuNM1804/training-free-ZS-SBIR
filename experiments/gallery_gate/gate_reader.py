"""Read and factorize the unchanged final QuickGELU MLP."""
import torch
from torch.nn.functional import normalize


class GateReader:
    def __init__(self,model):
        self.model=model;self.v=model.visual;self.block=self.v.transformer.resblocks[-1]
        self.handles=[self.block.ln_2.register_forward_pre_hook(self.capture_y),self.block.mlp.c_fc.register_forward_hook(self.capture_z)]

    def capture_y(self,module,args):self.y=args[0][0].detach()
    def capture_z(self,module,args,output):self.z=output[0].detach()

    def project(self,y,z,gate):
        return normalize((self.v.ln_post(y+self.block.mlp.c_proj(z*gate))@self.v.proj).float(),dim=-1)

    @torch.inference_mode()
    def __call__(self,pixels):
        native=normalize(self.model.encode_image(pixels).float(),dim=-1)
        gate=(1.702*self.z).sigmoid()
        error=float((self.block.mlp.gelu(self.z)-self.z*gate).abs().max());assert error==0
        reconstruction=float((self.project(self.y,self.z,gate)-native).abs().max());assert reconstruction<2e-6
        return dict(native=native,y=self.y,z=self.z,gate=gate),reconstruction

    def close(self):
        for h in self.handles:h.remove()

"""Expose the native projected patch tokens from the frozen CLIP image encoder."""
import torch
from torch.nn.functional import normalize

class NativeTokens:
    def __init__(self,model):
        self.model=model;self.tokens=None
        self.hook=model.visual.transformer.resblocks[-1].register_forward_hook(self.capture)

    def capture(self,module,args,result):self.tokens=result.detach()

    @torch.inference_mode()
    def __call__(self,pixels):
        visual=self.model.visual
        native=normalize(self.model.encode_image(pixels).float(),dim=-1)
        tokens=normalize((visual.ln_post(self.tokens.permute(1,0,2))@visual.proj).float(),dim=-1)
        error=float((tokens[:,0]-native).abs().max());assert error<2e-6,error
        return dict(native_cls=native,patch_tokens=tokens[:,1:]),dict(projection_error=torch.tensor([error]))

    def close(self):self.hook.remove()

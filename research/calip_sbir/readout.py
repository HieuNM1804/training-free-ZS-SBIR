"""CALIP zero-shot equations with a frozen native ViT patch readout."""
import torch
from torch.nn.functional import normalize

class CalipReader:
    def __init__(self,model):
        self.model=model;self.tokens=None
        self.handle=model.visual.transformer.resblocks[-1].register_forward_hook(self.capture)

    def capture(self,module,args,out):self.tokens=out.detach().permute(1,0,2)

    def __call__(self,pixels,text):
        native=normalize(self.model.encode_image(pixels).float(),dim=1)
        visual=self.model.visual
        all_features=normalize(visual.ln_post(self.tokens)@visual.proj,dim=-1)
        identity=(all_features[:,0]-native).abs().max().item()
        patches=all_features[:,1:]
        agreement=2*(patches@text.T)
        text_attention=agreement.softmax(1)
        visual_attention=agreement.softmax(2)
        adapted_text=text_attention.transpose(1,2)@patches
        adapted_visual=visual_attention@text
        pooled=adapted_visual.mean(1)+adapted_visual.max(1).values
        base=100*native@text.T
        branch1=100*(native[:,None]*adapted_text).sum(-1)
        branch2=100*pooled@text.T
        # Uniform attention produces no spatially conditioned evidence.
        uniform1=100*(native*patches.mean(1)).sum(-1,keepdim=True).expand_as(base)
        uniform2=(200*text.mean(0)@text.T)[None].expand_as(base)
        return torch.stack((base,branch1,branch2,uniform1,uniform2),1),identity

    def close(self):self.handle.remove()

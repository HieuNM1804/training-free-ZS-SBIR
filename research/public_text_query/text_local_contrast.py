"""Contrast narrow and broad text hypotheses for one independent sketch."""
import torch
from torch.nn.functional import normalize
from text_entropy import TextEntropy

class TextLocalContrast(TextEntropy):
    @torch.inference_mode()
    def variants(self,sketches):
        domain,common,basis,scale,atoms=self.input_geometry
        raw=normalize(sketches.double(),dim=-1)
        q=normalize(raw-(raw@domain)@domain.T,dim=-1)
        semantic=normalize(q-(q@common)@common.T,dim=-1)
        q=normalize((semantic@basis)*scale,dim=-1)
        logits=q@atoms.T
        target,basis,scale=self.output_geometry
        scores,ids=logits.topk(32,dim=-1)
        weights=(30*scores).softmax(-1);rows=[]
        for lo in range(0,len(q),128):rows.append((weights[lo:lo+128,:,None]*target[ids[lo:lo+128]]).sum(1))
        positive=torch.cat(rows);result={}
        for temperature in [0,3,10]:
            broad=(temperature*logits).softmax(-1)@target
            for strength in [0,0.25,0.5,1.0]:
                text=positive-strength*broad
                text=normalize(((text@basis)*scale)@basis.T,dim=-1)
                result[f'localcontrast_{temperature}x{strength}']=normalize(text+0.1*semantic,dim=-1).float()
        return result

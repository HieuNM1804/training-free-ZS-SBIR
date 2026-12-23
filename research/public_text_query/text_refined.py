"""Seen-only refinement of a spectrally corrected text posterior query."""
import torch
from torch.nn.functional import normalize
from text_target_spectral import TextTargetSpectral

class TextRefined(TextTargetSpectral):
    def __init__(self,encoder,words,geometry='joint_4x1x2',spectral='spectral_0.25x0.1',target_choice='target_1.0x0.1',fusion='targetfusion_text',**unused):
        super().__init__(encoder,words,geometry=geometry,spectral=spectral)
        power,floor=map(float,spectral.split('_')[1].split('x'))
        self.input_scale=(self.spectrum+floor*self.spectrum.max()).pow(-power/2)
        self.atoms=normalize(self.dictionary_coordinates*self.input_scale,dim=-1)
        if target_choice=='target_plain':self.output_scale=torch.ones_like(self.output_spectrum)
        else:
            power,floor=map(float,target_choice.split('_')[1].split('x'))
            self.output_scale=(self.output_spectrum+floor*self.output_spectrum.max()).pow(-power/2)
        self.fusion=fusion

    @torch.inference_mode()
    def variants(self,sketches):
        raw=normalize(sketches.double(),dim=-1)
        q=normalize(raw-(raw@self.source_axis)@self.source_axis.T,dim=-1)
        semantic=normalize(q-(q@self.common_axis)@self.common_axis.T,dim=-1)
        q=normalize((semantic@self.basis)*self.input_scale,dim=-1)
        logits=q@self.atoms.T;result={}
        for count in [4,8,16,32,64,128]:
            scores,ids=logits.topk(count,dim=-1)
            for temperature in [10,30,100]:
                weights=(temperature*scores).softmax(-1);rows=[]
                for lo in range(0,len(q),128):
                    rows.append((weights[lo:lo+128,:,None]*self.targets[ids[lo:lo+128]]).sum(1))
                text=torch.cat(rows)
                text=normalize(((text@self.output_basis)*self.output_scale)@self.output_basis.T,dim=-1)
                for kind,detail in [('raw',raw),('semantic',semantic),('residual',semantic-(semantic*text).sum(-1,keepdim=True)*text)]:
                    prefix='targetfusion_'+kind
                    if self.fusion.startswith(prefix):text=normalize(text+float(self.fusion[len(prefix):])*detail,dim=-1)
                result[f'refined_{count}x{temperature}']=text.float()
        return result

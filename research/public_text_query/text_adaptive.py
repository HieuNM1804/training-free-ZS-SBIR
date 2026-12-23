"""Sparse per-query concept probabilities without gallery-dependent calibration."""
import torch
from torch.nn.functional import normalize
from text_refined import TextRefined

class TextAdaptive(TextRefined):
    @staticmethod
    def probabilities(logits,alpha):
        if alpha==1:return logits.softmax(-1)
        lower=logits.max(-1,keepdim=True).values-1/(alpha-1)
        upper=logits.max(-1,keepdim=True).values
        for _ in range(64):
            threshold=(lower+upper)/2
            mass=((alpha-1)*(logits-threshold)).clamp_min(0).pow(1/(alpha-1)).sum(-1,keepdim=True)
            lower=torch.where(mass>1,threshold,lower)
            upper=torch.where(mass>1,upper,threshold)
        values=((alpha-1)*(logits-(lower+upper)/2)).clamp_min(0).pow(1/(alpha-1))
        assert (values.sum(-1)-1).abs().max()<1e-8
        return values

    @torch.inference_mode()
    def variants(self,sketches):
        raw=normalize(sketches.double(),dim=-1)
        q=normalize(raw-(raw@self.source_axis)@self.source_axis.T,dim=-1)
        semantic=normalize(q-(q@self.common_axis)@self.common_axis.T,dim=-1)
        q=normalize((semantic@self.basis)*self.input_scale,dim=-1)
        logits=q@self.atoms.T;result={}
        for alpha in [1.0,1.25,1.5,2.0]:
            for temperature in [3,10,30,100]:
                weights=self.probabilities(temperature*logits,alpha)
                text=weights@self.targets
                text=normalize(((text@self.output_basis)*self.output_scale)@self.output_basis.T,dim=-1)
                for kind,detail in [('raw',raw),('semantic',semantic),('residual',semantic-(semantic*text).sum(-1,keepdim=True)*text)]:
                    prefix='targetfusion_'+kind
                    if self.fusion.startswith(prefix):text=normalize(text+float(self.fusion[len(prefix):])*detail,dim=-1)
                result[f'adaptive_{alpha}x{temperature}']=text.float()
        return result

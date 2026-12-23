"""Preserve sketch detail around a text query with corrected output geometry."""
import torch
from torch.nn.functional import normalize
from text_target_spectral import TextTargetSpectral

class TextTargetFusion(TextTargetSpectral):
    def __init__(self,encoder,words,geometry='joint_4x1x2',spectral='spectral_0.25x0.1',target_choice='target_1.0x0.1',**unused):
        super().__init__(encoder,words,geometry=geometry,spectral=spectral)
        self.target_choice=target_choice

    @torch.inference_mode()
    def variants(self,sketches):
        text=super().variants(sketches)[self.target_choice].double()
        raw=normalize(sketches.double(),dim=-1)
        axis=self.source_axis;common=self.common_axis
        semantic=raw-(raw@axis)@axis.T
        semantic=normalize(semantic-(semantic@common)@common.T,dim=-1)
        residual=semantic-(semantic*text).sum(-1,keepdim=True)*text
        outputs={'targetfusion_text':text.float()}
        for name,detail in [('raw',raw),('semantic',semantic),('residual',residual)]:
            for weight in [0.05,0.1,0.25,0.5]:
                outputs[f'targetfusion_{name}{weight}']=normalize(text+weight*detail,dim=-1).float()
        return outputs

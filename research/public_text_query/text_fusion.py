"""A text-space query retains optional independently computed sketch detail."""
import torch
from torch.nn.functional import normalize
from text_spectral import TextSpectral

class TextFusion(TextSpectral):
    def __init__(self,encoder,words,geometry='joint_4x1x2',spectral='spectral_0.25x0.1',**unused):
        super().__init__(encoder,words,geometry=geometry)
        self.spectral_choice=spectral

    @torch.inference_mode()
    def variants(self,sketches):
        text=super().variants(sketches)[self.spectral_choice].double()
        raw=normalize(sketches.double(),dim=-1)
        axis=self.source_axis;common=self.common_axis
        semantic=raw-(raw@axis)@axis.T
        semantic=normalize(semantic-(semantic@common)@common.T,dim=-1)
        vectors={'raw':raw,'semantic':semantic,
                 'residual':semantic-(semantic*text).sum(-1,keepdim=True)*text}
        result={'fusion_text':text.float()}
        for source,visual in vectors.items():
            for weight in [0.1,0.25,0.5,1.0,2.0]:
                result[f'fusion_{source}{weight}']=normalize(text+weight*visual,dim=-1).float()
        return result

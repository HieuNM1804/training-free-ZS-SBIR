"""Query-only target-text spectral correction with no photo statistics."""
import torch
from torch.nn.functional import normalize
from text_spectral import TextSpectral

class TextTargetSpectral(TextSpectral):
    def __init__(self,encoder,words,geometry='joint_4x1x2',spectral='spectral_0.25x0.1',**unused):
        super().__init__(encoder,words,geometry=geometry)
        self.spectral_choice=spectral
        _,values,vh=torch.linalg.svd(self.targets,full_matrices=False)
        self.output_basis=vh.T.contiguous()
        self.output_spectrum=values.square()/len(words)

    @torch.inference_mode()
    def variants(self,sketches):
        base=super().variants(sketches)[self.spectral_choice].double()
        coordinates=base@self.output_basis
        outputs={'target_plain':base.float()}
        for power in [0.125,0.25,0.5,1.0]:
            for floor in [0.01,0.1,1.0]:
                scale=(self.output_spectrum+floor*self.output_spectrum.max()).pow(-power/2)
                text=(coordinates*scale)@self.output_basis.T
                outputs[f'target_{power}x{floor}']=normalize(text,dim=-1).float()
        return outputs

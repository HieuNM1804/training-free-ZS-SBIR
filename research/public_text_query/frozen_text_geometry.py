"""Public text geometry with vocabulary size inferred from the fixed text bank."""
import torch
from torch.nn.functional import normalize

class FrozenTextGeometry:
    @torch.inference_mode()
    def __init__(self, sketch_text, photo_text):
        count=sketch_text.shape[0]
        assert count>=512 and sketch_text.shape == photo_text.shape == (count, 512)
        assert not sketch_text.requires_grad and not photo_text.requires_grad
        source, target = sketch_text.double(), photo_text.double()
        _, _, vh = torch.linalg.svd(source-target, full_matrices=False)
        self.domain = vh[:4].T.contiguous()
        source = normalize(source-(source@self.domain)@self.domain.T, dim=-1)
        _, _, vh = torch.linalg.svd(source, full_matrices=False)
        self.common = vh[:1].T.contiguous()
        source = normalize(source-(source@self.common)@self.common.T, dim=-1)
        _, values, vh = torch.linalg.svd(source, full_matrices=False)
        self.source_basis = vh.T.contiguous()
        spectrum = values.square()/count
        self.source_scale = (spectrum+0.1*spectrum.max()).pow(-0.125)
        self.source = normalize((source@self.source_basis)*self.source_scale, dim=-1)
        _, _, vh = torch.linalg.svd(target, full_matrices=False)
        axes = vh[:2].T.contiguous()
        self.target = normalize(target-(target@axes)@axes.T, dim=-1)
        _, values, vh = torch.linalg.svd(self.target, full_matrices=False)
        self.target_basis = vh.T.contiguous()
        spectrum = values.square()/count
        self.target_scale = (spectrum+0.1*spectrum.max()).pow(-0.5)

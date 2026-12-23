"""Standalone inductive sketch-to-text query; accepts no gallery or labels."""
import torch
from torch.nn.functional import normalize


class FrozenTextQuery:
    configuration = dict(domain_rank=4, source_common_rank=1, target_common_rank=2,
        source_power=0.25, source_floor=0.1, target_power=1.0, target_floor=0.1,
        concepts=64, temperature=30, sketch_detail=0.1)

    @torch.inference_mode()
    def __init__(self, sketch_text, photo_text):
        assert sketch_text.shape == photo_text.shape == (601, 512)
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
        spectrum = values.square()/601
        self.source_scale = (spectrum+0.1*spectrum.max()).pow(-0.125)
        self.source = normalize((source@self.source_basis)*self.source_scale, dim=-1)
        _, _, vh = torch.linalg.svd(target, full_matrices=False)
        axes = vh[:2].T.contiguous()
        self.target = normalize(target-(target@axes)@axes.T, dim=-1)
        _, values, vh = torch.linalg.svd(self.target, full_matrices=False)
        self.target_basis = vh.T.contiguous()
        spectrum = values.square()/601
        self.target_scale = (spectrum+0.1*spectrum.max()).pow(-0.5)

    @torch.inference_mode()
    def __call__(self, sketches):
        assert sketches.ndim == 2 and sketches.shape[1] == 512
        assert torch.isfinite(sketches).all()
        outputs = []
        for batch in sketches.split(128):
            query = normalize(batch.double(), dim=-1)
            query = normalize(query-(query@self.domain)@self.domain.T, dim=-1)
            semantic = normalize(query-(query@self.common)@self.common.T, dim=-1)
            query = normalize((semantic@self.source_basis)*self.source_scale, dim=-1)
            values, ids = (query@self.source.T).topk(64, dim=-1)
            weights = (30*values).softmax(-1)
            text = (weights[:,:,None]*self.target[ids]).sum(1)
            text = normalize(((text@self.target_basis)*self.target_scale)@self.target_basis.T, dim=-1)
            outputs.append(normalize(text+0.1*semantic, dim=-1).float())
        return torch.cat(outputs)

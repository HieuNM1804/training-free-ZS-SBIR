"""One text anchor guides a sketch query; raw gallery vectors are untouched."""
import torch
from torch.nn.functional import normalize
from text_top1 import TextTop1


class TextAnchor(TextTop1):
    @torch.inference_mode()
    def variants(self, sketches):
        target, ids = self.encode(sketches)
        query = normalize(sketches.double(), dim=-1)
        source = self.source[ids]
        target = target.double()
        reflection_axis = normalize(source - target, dim=-1)
        reflected = query - 2 * (query * reflection_axis).sum(-1, keepdim=True) * reflection_axis
        assert torch.allclose(reflected.norm(dim=-1), query.norm(dim=-1), atol=1e-10, rtol=1e-10)
        mapped_anchor = source - 2 * (source * reflection_axis).sum(-1, keepdim=True) * reflection_axis
        assert torch.allclose(mapped_anchor, target, atol=1e-6, rtol=1e-6)
        residual = query - (query * source).sum(-1, keepdim=True) * source
        result = {'text_top1': target, 'anchor_reflection': reflected,
                  'anchor_translation': query + target - source}
        for weight in [0.25, 0.5, 1.0, 2.0]:
            result['text_residual_' + str(weight)] = target + weight * residual
        return {name: normalize(value, dim=-1).float() for name, value in result.items()}

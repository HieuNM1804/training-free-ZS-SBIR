"""A single selected text vector with shared public-text directions removed."""
import torch
from torch.nn.functional import normalize
from text_denoise import TextDenoise


class TextContrast(TextDenoise):
    def __init__(self, encoder, words, source_rank=0):
        super().__init__(encoder, words)
        self.source_rank = source_rank
        _, self.target_spectrum, vh = torch.linalg.svd(self.target.double(), full_matrices=False)
        self.target_axes = vh.T.contiguous()
        self.target_ranks = [0, 1, 2, 4, 8, 16, 32]

    @torch.inference_mode()
    def variants_for_source(self, sketches, source_rank):
        text, _ = self.encode_rank(sketches, source_rank)
        text = text.double()
        result = {}
        for rank in self.target_ranks:
            axes = self.target_axes[:, :rank]
            query = normalize(text - (text @ axes) @ axes.T, dim=-1).float()
            assert torch.isfinite(query).all()
            result['contrast_' + str(rank)] = query
        return result

    @torch.inference_mode()
    def variants(self, sketches):
        return self.variants_for_source(sketches, self.source_rank)

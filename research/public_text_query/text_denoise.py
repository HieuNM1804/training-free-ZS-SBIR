"""Remove text-defined modality directions before selecting one text query."""
import torch
from torch.nn.functional import normalize
from text_top1 import TextTop1

class TextDenoise(TextTop1):
    def __init__(self, encoder, words):
        super().__init__(encoder, words)
        differences = self.source - self.target.double()
        _, self.singular_values, vh = torch.linalg.svd(differences, full_matrices=False)
        effective = int((self.singular_values > 1e-8).sum())
        self.axes = vh.T[:, :effective].contiguous()
        self.ranks = [0, 1, 2, 4, 8, 16, 32]

    @torch.inference_mode()
    def encode_rank(self, sketches, rank):
        assert rank in self.ranks
        basis = self.axes[:, :rank]
        source = self.source - (self.source @ basis) @ basis.T
        source = normalize(source, dim=-1)
        indices = []
        for batch in sketches.split(128):
            queries = batch.double()
            queries = normalize(queries - (queries @ basis) @ basis.T, dim=-1)
            indices.append((queries @ source.T).argmax(-1))
        ids = torch.cat(indices)
        return self.target[ids], ids

    @torch.inference_mode()
    def variants(self, sketches):
        return {'denoise_' + str(rank): self.encode_rank(sketches, rank)[0]
                for rank in self.ranks}

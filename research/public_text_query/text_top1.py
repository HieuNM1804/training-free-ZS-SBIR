"""Sketch -> one frozen public text hypothesis -> cosine against raw RGB."""
import torch
from torch.nn.functional import normalize


class TextTop1:
    def __init__(self, encoder, words):
        assert len(words) == len(set(words)) == 601
        self.words = tuple(words)
        self.source = encoder.encode(['a sketch of a ' + w + '.' for w in words]).double()
        self.target = encoder.encode(['a photo of a ' + w + '.' for w in words])
        assert self.source.shape == self.target.shape == (601, 512)
        assert not self.source.requires_grad and not self.target.requires_grad

    @torch.inference_mode()
    def encode(self, sketches):
        assert sketches.ndim == 2 and sketches.shape[1] == 512
        indices = []
        for block in sketches.split(128):
            scores = normalize(block.double(), dim=1) @ self.source.T
            indices.append(scores.argmax(1))
        ids = torch.cat(indices)
        return self.target[ids], ids

    @torch.inference_mode()
    def audit(self, sketches):
        sample = sketches[:17]
        together, ids = self.encode(sample)
        separately = [self.encode(row[None]) for row in sample]
        assert torch.equal(ids, torch.cat([item[1] for item in separately]))
        assert torch.equal(together, torch.cat([item[0] for item in separately]))
        reverse, reverse_ids = self.encode(sample.flip(0))
        assert torch.equal(ids, reverse_ids.flip(0))
        assert torch.equal(together, reverse.flip(0))
        return dict(query_batch_independent=True, query_order_independent=True,
                    gallery_used_in_transform=False, class_labels_used_in_transform=False)

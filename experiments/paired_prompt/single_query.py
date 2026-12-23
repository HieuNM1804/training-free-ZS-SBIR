"""Retrieval boundary: a photo index and exactly one uint8 RGB sketch per call."""
from pathlib import Path
import hashlib
import json

import torch
from torch.nn.functional import normalize

from .pooling import neighbors
from .vote import matrix, votes


class PhotoIndex:
    @classmethod
    @torch.inference_mode()
    def from_checkpoint(cls, checkpoint, photo_batches, device="cuda"):
        """Build once from frozen resources and batches of unlabeled RGB photos."""
        from baselines.text601_k8_sum.native_clip import build_model
        from experiments.ext1_pair_replay.role_zsingle import text_bank
        from tf_sbir.data import CLIP_MEAN, CLIP_STD

        lock = json.loads(Path(__file__).with_name("vote-lock.json").read_bytes())
        with Path(checkpoint).open("rb") as f:
            digest = hashlib.sha256()
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != lock["checkpoint"]:
            raise ValueError("Expected the locked ViT-B/32 checkpoint")
        weights = torch.jit.load(str(checkpoint), map_location="cpu").state_dict()
        clip = build_model(weights).float().eval().requires_grad_(False).to(device)
        return cls(clip.visual, text_bank(clip), photo_batches, CLIP_MEAN, CLIP_STD)

    @torch.inference_mode()
    def __init__(self, visual, banks, photo_batches, mean, std):
        self._visual = visual.eval().requires_grad_(False)
        self._mean, self._std = [banks.new_tensor(x)[:, None, None] for x in (mean, std)]
        self._query_words = banks[0]
        photos = torch.cat([self._encode(b) for b in photo_batches])
        self._gallery = (100 * (photos @ banks[1].T)).softmax(dim=1)
        self._graph = matrix(neighbors(photos, 256)).T if len(photos) > 256 else None

    def _encode(self, batch):
        if batch.dtype != torch.uint8 or batch.ndim != 4 or batch.shape[1:] != (224, 224, 3):
            raise ValueError("Expected uint8 RGB images at 224 x 224")
        x = batch.to(self._mean.device).permute(0, 3, 1, 2).contiguous().float() / 255
        return normalize(self._visual((x - self._mean) / self._std).float(), dim=1)

    @torch.inference_mode()
    def scores(self, sketch, *, rerank=False):
        """Return one score per photo in index order, without any query cache."""
        if not isinstance(sketch, torch.Tensor) or sketch.shape != (224, 224, 3):
            raise ValueError("Expected one sketch, without a batch dimension")
        q = self._encode(sketch.unsqueeze(0))
        z = (100 * (q @ self._query_words.T)).softmax(dim=1) @ self._gallery.T
        if rerank:
            if self._graph is None:
                raise ValueError("Voting requires at least 257 photos")
            z = next(votes(z, self._graph)) / 1.50001
        return z[0]

"""Inductive single-pass CLIP retrieval for the structural ablation (local_joint)."""

from threading import RLock

import torch
from torch.nn import functional as F

from tf_sbir.local_agreement_retrieval import LocalAgreementRetrieval
from tf_sbir.patch_relation_geometry import PatchRelations, remove


def relation_code(patches, model):
    """Remove additive site and shared-displacement terms from squared distances."""
    x = patches.double()
    x = x-x.mean(2, keepdim=True)
    x = x-x.mean(1, keepdim=True)
    gram = x @ x.transpose(1, 2)
    # Norms of the two endpoints are additive site effects and cancel exactly.
    edges = -2*gram[:, model.left, model.right]
    z = remove(remove(edges, model.site), model.partial)
    return F.normalize(z, dim=1).float()


class PatchRelationRetrieval(LocalAgreementRetrieval):
    """Score one sketch against arbitrary photo batches, keeping all input rows."""

    def __init__(self, checkpoint, anchors, assets=None):
        super().__init__(checkpoint, anchors, assets)
        self._lock = RLock()
        self.relations = PatchRelations(device="cuda")

    @torch.inference_mode()
    def encode(self, images, role):
        if role not in ("photo", "sketch"):
            raise ValueError("Expected photo or sketch")
        patches = []

        def save(layer, inputs, output):
            patches.append(output[1:].transpose(0, 1))

        with self._lock:
            hook = self.reader.blocks[7].register_forward_hook(save)
            try:
                result = super().encode(images, role)
            finally:
                hook.remove()
            if len(patches) != 1:
                raise RuntimeError("Expected one pass through block 8")
            result["structure"] = relation_code(patches[0], self.relations)
        return result

    @staticmethod
    @torch.inference_mode()
    def scores(sketches, photos):
        original = LocalAgreementRetrieval.scores(sketches, photos)
        agreement = sketches["structure"] @ photos["structure"].T
        return original * (agreement - 1.).exp()

"""One-pass structural read of a sketch at input and a photo at block 8."""

from threading import Lock

import torch

from experiments.depiction_cross_moments import gaussian
from tf_sbir.conditional_agreement_posterior import weighted
from tf_sbir.patch_relation_retrieval import PatchRelations, relation_code
from tf_sbir.static_patch_retrieval import StaticPatchRetrieval
from tf_sbir.structure_conditioned_agreement import explained, maximal


class StructureConditionedRetrieval(StaticPatchRetrieval):
    """Rows use only the current RGB input, the fixed model and the approved seen bank."""

    @torch.inference_mode()
    def __init__(self, checkpoint, anchors, reference_batches, assets=None):
        super().__init__(checkpoint, anchors, reference_batches, assets)
        self._structure_lock = Lock()
        self.grid = PatchRelations(device="cuda")

    @torch.inference_mode()
    def encode(self, images, role):
        if role not in ("sketch", "photo"):
            raise ValueError("Unknown domain")
        reads = []

        def capture(layer, inputs, output):
            batch = output if role == "sketch" else output.transpose(0, 1)
            reads.append(relation_code(batch[:, 1:], self.grid))

        with self._structure_lock:
            layer = self.reader.visual.ln_pre if role == "sketch" else self.reader.blocks[7]
            hook = layer.register_forward_hook(capture)
            try:
                values = super().encode(images, role)
            finally:
                hook.remove()
        if len(reads) != 1:
            raise RuntimeError("Expected one structural read from one pass")
        values["structure"] = reads[0]
        return values

    @staticmethod
    @torch.inference_mode()
    def scores(sketches, photos):
        kl = gaussian.divergence(sketches["inverse"], sketches["logdet"], photos["covariance"], photos["logdet"])
        text = sketches["point"] @ photos["point"].T
        visual = sketches["visual"] @ photos["visual"].T
        q, y = sketches["lexical"], photos["lexical"]
        t = explained(sketches["structure"], photos["structure"])
        agreement = weighted(q @ y.T, maximal(q, y), t)
        return agreement*(((text+visual)/2)*(-kl).exp())

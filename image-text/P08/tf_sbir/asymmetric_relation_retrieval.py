"""Asymmetric image relations for finding a source photo from a single original drawing."""

import torch

from tf_sbir.local_agreement_retrieval import LocalAgreementRetrieval
from tf_sbir.patch_relation_retrieval import PatchRelationRetrieval, relation_code


class AsymmetricRelationRetrieval(PatchRelationRetrieval):
    """Capture the sketch at ln_pre, the photo after block 8, using a single encoder pass."""

    @torch.inference_mode()
    def encode(self, images, role):
        if role not in ("sketch","photo"):
            raise ValueError("Expected sketch or photo")
        patches = []

        def read(layer, inputs, output):
            seq = output if role=="sketch" else output.transpose(0,1)
            patches.append(seq[:,1:])

        with self._lock:
            layer = self.reader.visual.ln_pre if role=="sketch" else self.reader.blocks[7]
            hook = layer.register_forward_hook(read)
            try:
                result = LocalAgreementRetrieval.encode(self,images,role)
            finally:
                hook.remove()
            if len(patches)!=1:
                raise RuntimeError("Expected exactly one pass through the selected layer")
            result["structure"] = relation_code(patches[0],self.relations)
        return result

    @staticmethod
    @torch.inference_mode()
    def structure_scores(sketch,photo):
        return sketch["structure"] @ photo["structure"].T

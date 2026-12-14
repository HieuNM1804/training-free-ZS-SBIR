"""One-pass static patch retrieval with the fixed initial CLS and no self key in the visual read."""

from threading import Lock

import torch
from torch.nn import functional as F

from tf_sbir.local_agreement_retrieval import LocalAgreementRetrieval
from tf_sbir.single_noun import geometry
from tf_sbir.static_patch_read import filters,read


class StaticPatchRetrieval(LocalAgreementRetrieval):
    """The same reference photos as anchors.pt are supplied once at initialization.

    Each reference batch is (row_ids, normalized_images), in the original anchor
    order. Inputs to encode follow the base API. No query or gallery is a reference.
    """

    @torch.inference_mode()
    def __init__(self, checkpoint, anchors, reference_batches, assets=None):
        super().__init__(checkpoint,anchors,assets)
        self._session = Lock()
        self.filters = filters(self.reader)
        ref = torch.load(anchors,weights_only=True,mmap=True)
        features = []
        pos = 0
        for names, images in reference_batches:
            if not len(images) or len(images)!=len(names) or list(names)!=ref["ids"][pos:pos+len(images)]:
                raise ValueError("The fixed seen photo rows must match anchors.pt")
            v = self.reader.visual
            x = v.conv1(images.cuda().float()).flatten(2).transpose(1,2)
            x = torch.cat((v.class_embedding.expand(len(x),1,-1),x),1)
            seq = v.ln_pre(x+v.positional_embedding).transpose(0,1)
            for layer in self.reader.blocks[:-2]:
                seq = layer(seq)
            current = self.reader.blocks[-2](seq)
            features.append(read(self.reader,current[1:],self.filters).cpu())
            pos += len(images)
        if pos != 4096 or pos != len(ref["ids"]):
            raise ValueError("Expected the entire fixed bank of 4096 seen photo rows")
        self.mean, self.white, _ = geometry(torch.cat(features))

    @torch.inference_mode()
    def encode(self, images, role):
        extra = []
        def capture(layer, inputs, output):
            extra.append(read(self.reader,output[1:],self.filters))
        with self._session:
            hook = self.reader.blocks[-2].register_forward_hook(capture)
            try:
                result = super().encode(images,role)
            finally:
                hook.remove()
        if len(extra)!=1:
            raise RuntimeError("Expected one original pass through block 11")
        result["original_visual"] = result["visual"]
        result["visual"] = F.normalize((extra[0]-self.mean) @ self.white)
        return result

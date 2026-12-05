"""Image-level API for the 75% text / 25% patch model selected on seen classes."""

import torch

from tf_sbir.data import normal_transform
from tf_sbir.text_visual_fusion import TextQuery, VisualReadouts, fused_gallery, fused_query


class TextPatchRetrieval:
    """Supply RGB PIL images; store the returned unit vectors and use one dot product."""

    def __init__(self, checkpoint, constants, device="cuda"):
        self.device = device
        self.transform = normal_transform()
        self.read = VisualReadouts(checkpoint, device)
        self.text = TextQuery(constants, device)

    def _images(self, images):
        pixels = torch.stack([self.transform(im.convert("RGB")) for im in images])
        return self.read(pixels.to(self.device))

    @torch.inference_mode()
    def encode_sketches(self, images):
        views = self._images(images)
        text, _, _ = self.text.describe(views["native"])
        return fused_query(text, views["patch"], .25)

    @torch.inference_mode()
    def encode_photos(self, images):
        views = self._images(images)
        return fused_gallery(views["native"], views["patch"])

"""Single-image inference for the locked B1 plus reflected CLS method on CUDA."""

from pathlib import Path
from threading import Lock

import torch
from torch.nn import functional as F

from experiments.depiction_cross_moments import gaussian
from experiments.layernorm_fiber import routes
from tf_sbir import depiction_cross_moments as moment
from tf_sbir import patch_logit_evidence as evidence
from tf_sbir.data import normal_transform
from tf_sbir.layernorm_fiber import Fiber
from tf_sbir.single_noun import NounMatch
from tf_sbir.text_visual_fusion import VisualReadouts, check_file


BANK_SHA = "97bc0d4bc1b79c2783c03ff8cb3fa078eacce0954a5c4029b43245a7a587762b"


class ReflectedRetrieval:
    """Encode each original image independently. Batch tensors are [N,3,224,224]."""

    def __init__(self, checkpoint, anchors, assets=None):
        root = Path(__file__).resolve().parents[1]
        assets = Path(assets) if assets else root / "baselines/text601_k8_sum"
        check_file(anchors, BANK_SHA)
        memory = torch.load(anchors, weights_only=True, mmap=True)
        self.reader = VisualReadouts(checkpoint)
        self.fiber = Fiber(self.reader)
        self.nouns = NounMatch(assets, memory)
        self.axes = (moment.axes(memory["native"], gaussian.DIM), moment.axes(memory["patch"], gaussian.DIM))
        self.transform = normal_transform()
        self._lock = Lock()

    def _read(self, pixels):
        ends = []
        # The scope of the hook is a single call, including when several threads
        # share this instance. Other last-block calls are serialized as well.
        hook = self.reader.blocks[-1].ln_2.register_forward_pre_hook(lambda layer, inputs: ends.append(inputs[0]))
        try:
            _, native, delta, values, error = evidence.decompose(self.reader, pixels)
        finally:
            hook.remove()
        if len(ends) != 2 or float(error) >= 6e-5:
            raise RuntimeError("Unexpected CLIP final-block decomposition")
        patch = F.normalize(values.sum(1))
        size = delta.norm(dim=2)
        total = size.sum(1, keepdim=True).clamp_min(1e-20)
        mass = size / total
        parts = values / values.sum(1).norm(dim=1).clamp_min(1e-20)[:, None, None]
        local = moment.describe(native, patch, parts, F.normalize(delta, dim=2).half().float(),
                                mass, total[:, 0], *self.axes)
        fields = {k: local[k].half().cpu() for k in ("mean_uu", "mean_vv", "mean_cross", "mean_shuffled")}
        cov = gaussian.codes(fields, "mean", False)["joint"]
        return ends[0], ends[1] - ends[0], native, patch, mass, total, values, cov

    @torch.inference_mode()
    def encode(self, images, role):
        """Accept an iterable of PIL originals or a preprocessed float tensor."""
        if role not in ("sketch", "photo"):
            raise ValueError("Expected sketch or photo")
        if isinstance(images, torch.Tensor):
            batch = images
        else:
            batch = torch.stack([self.transform(image.convert("RGB")) for image in images])
        if batch.ndim != 4 or batch.shape[1:] != (3, 224, 224) or not batch.is_floating_point() or not len(batch):
            raise ValueError("Expected a non-empty normalized image batch")
        with self._lock:
            c, m, u, patch, mass, total, values, cov = self._read(batch.cuda().float())
            reflected, _ = routes.candidate(self.fiber, c, m, "exchange")
        visual = F.normalize((patch - self.nouns.pmu) @ self.nouns.pwhite)
        if role == "sketch":
            words = self.nouns.draw
            dirs = F.normalize(values, dim=2)
            local = u[:, None, :] + total[:, :, None] * (dirs - (mass[:, :, None] * dirs).sum(1, keepdim=True))
            mix = (mass[:, :, None] * (100 * (local @ words.T)).softmax(2)).sum(1)
            shift = 100 * ((reflected - u) @ words.T)
            prior = self.nouns.prior(reflected, 601, 10).float()
            lexical = (.5 * (mix.clamp_min(1e-35).log() + shift + prior.clamp_min(1e-35).log())).softmax(1)
            point = F.normalize(self.nouns.prior(reflected, 601, 30).float() @ self.nouns.dual_atoms)
            matrix = cov[1]
        else:
            words = self.nouns.photo
            raw = (100 * (u @ words.T)).softmax(1)
            shift = 100 * ((reflected - u) @ words.T)
            lexical = (raw.clamp_min(1e-35).log() + shift).softmax(1)
            point = F.normalize(reflected @ self.nouns.white)
            matrix = cov[0]
        return {"lexical": lexical, "point": point, "visual": visual,
                "inverse" if role == "sketch" else "covariance": matrix.cuda(), "logdet": cov[2].cuda()}

    @staticmethod
    @torch.inference_mode()
    def scores(sketches, photos):
        """Return all pairwise scores in input order, retaining repeated rows."""
        kl = gaussian.divergence(sketches["inverse"], sketches["logdet"], photos["covariance"], photos["logdet"])
        agreement = sketches["lexical"] @ photos["lexical"].T
        visual = sketches["visual"] @ photos["visual"].T
        text = sketches["point"] @ photos["point"].T
        return agreement * (((text + visual) / 2) * (-kl).exp())

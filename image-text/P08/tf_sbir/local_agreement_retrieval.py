"""One original image per descriptor, using local B1 agreement before patch pooling."""

import torch
from torch.nn import functional as F

from experiments.layernorm_fiber import routes
from tf_sbir.reflected_retrieval import ReflectedRetrieval


def local_agreement(u, reflected, prior, mass, total, values, words):
    directions = F.normalize(values, dim=2)
    centered = directions - (mass[:, :, None] * directions).sum(1, keepdim=True)
    local = u[:, None, :] + total[:, :, None] * centered
    votes = (100 * (local @ words.T)).softmax(2)
    pooled = (mass[:, :, None] * votes.sqrt()).sum(1)
    change = 100 * ((reflected - u) @ words.T)
    weights = (change - change.max(1, keepdim=True).values).exp()
    return F.normalize(pooled * (weights * prior).sqrt(), p=1, dim=1)


class LocalAgreementRetrieval(ReflectedRetrieval):
    """Defaults are the frozen 5154ce0 configuration, including the unchanged photo readout."""

    @torch.inference_mode()
    def encode(self, images, role):
        if role != "sketch":
            return super().encode(images, role)
        if isinstance(images, torch.Tensor):
            batch = images
        else:
            batch = torch.stack([self.transform(image.convert("RGB")) for image in images])
        if batch.ndim != 4 or batch.shape[1:] != (3, 224, 224) or not batch.is_floating_point() or not len(batch):
            raise ValueError("Expected a non-empty normalized image batch")
        with self._lock:
            c, m, u, patch, mass, total, values, cov = self._read(batch.cuda().float())
            reflected, _ = routes.candidate(self.fiber, c, m, "exchange")
        prior = self.nouns.prior(reflected, 601, 10).float()
        lexical = local_agreement(u, reflected, prior, mass, total, values, self.nouns.draw)
        point = F.normalize(self.nouns.prior(reflected, 601, 30).float() @ self.nouns.dual_atoms)
        visual = F.normalize((patch - self.nouns.pmu) @ self.nouns.pwhite)
        return {"lexical": lexical, "point": point, "visual": visual, "inverse": cov[1].cuda(),
                "logdet": cov[2].cuda()}

"""One reference photograph for reading the relative evidence of competing public words in frozen CLIP."""

import torch


def choose_contexts(probabilities, rival_words, random_indices):
    """Choose the maximum weakest-word support and a control matched on total word mass.

    The returned indices are local to this gallery. random_indices is supplied by the caller
    so the same label-free control is reproducible regardless of batching.
    """
    if probabilities.ndim != 2 or rival_words.ndim != 2 or len(probabilities) < 2:
        raise ValueError("Expected an image-by-word gallery and at least two reference images")
    evidence = probabilities.T.contiguous()[rival_words]
    weakest = evidence.amin(dim=1)
    total = evidence.sum(dim=1)
    designed = weakest.argmax(dim=1)
    mass = total.gather(1,designed[:,None])
    difference = (total-mass).abs()
    difference.scatter_(1,designed[:,None],torch.inf)
    matched = difference.argmin(dim=1)
    row = torch.arange(len(rival_words),device=designed.device)
    ids = torch.stack((designed,random_indices,matched),dim=1)
    return ids, weakest[row[:,None],ids], total[row[:,None],ids]


def demix_visual_output(mixed, reference, sketch, alpha):
    """MI-O applied before visual L2 normalization, expressed in units of the original sketch."""
    if not 0 < alpha <= 1:
        raise ValueError("A positive sketch coefficient in (0,1] is required")
    norm = sketch.double().norm(dim=-1,keepdim=True)
    if (norm<=0).any():
        raise ValueError("Zero pre-normalization output from the visual encoder")
    return (mixed.double()-(1-alpha)*reference.double())/(alpha*norm)


class RivalDecoder:
    """Replace relationships inside the rival set, preserving the original mean head-to-rival logit."""

    def __init__(self, source_views, words, drawing_text, photo_text, scale):
        self.views = source_views.double()
        self.length = self.views.norm(dim=-1,keepdim=True)
        self.unit = self.views/self.length
        self.drawing = drawing_text
        self.scale = scale
        src,dst = drawing_text[words].double(),photo_text[words].double()
        self.rows = src[:,:1]-src[:,1:]
        self.text_axes = dst[:,:1]-dst[:,1:]
        self.axes,self.triangular = torch.linalg.qr(self.rows.mT,mode="reduced")
        if self.triangular.diagonal(dim1=-2,dim2=-1).abs().min().item()<1e-7:
            raise ValueError("The nominated word contrast space is not full rank")
        native = self.unit@self.rows.mT
        self.mean_margin = native.mean(dim=2,keepdim=True)

    def margins(self, readings):
        target = readings.double()@self.text_axes.mT
        return target-target.mean(dim=2,keepdim=True)+self.mean_margin

    def posterior(self, readings):
        goal = self.margins(readings)
        coeff = torch.linalg.solve_triangular(self.triangular.mT,goal.mT,upper=False)
        coeff_norm = coeff.norm(dim=1,keepdim=True)
        clipped = coeff_norm>1.+1e-10
        coeff = coeff/coeff_norm.clamp_min(1.)
        original = self.unit.mT
        complement = original - self.axes@(self.axes.mT@original)
        complement_norm = complement.norm(dim=1,keepdim=True)
        if complement_norm.min().item()<1e-9:
            raise ValueError("Non-unique closest unit vector")
        radius = (1-coeff.square().sum(dim=1,keepdim=True)).clamp_min(0.).sqrt()
        corrected = (self.axes@coeff + radius*complement/complement_norm).mT
        probabilities = []
        for view in range(self.views.shape[1]):
            v = (corrected[:,view]*self.length[:,view]).float()
            probabilities.append((self.scale*(v@self.drawing.T)).softmax(dim=1))
        return torch.stack(probabilities,dim=1).mean(dim=1),clipped.squeeze(1)

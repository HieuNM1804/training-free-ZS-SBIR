"""Full benchmark metrics; canonical checks do not subsample reported AP."""
import torch

@torch.inference_mode()
def evaluate(query, gallery, qlabels, glabels, split, score, canonical):
    cut = 200 if split == 'sketchy_2' else len(gallery)
    precision_k = 200 if split == 'sketchy_2' else 100
    levels = torch.linspace(.75, -.75, cut)
    ordered = torch.stack((levels, (1-levels.square()).sqrt()), 1)
    aps, precisions = [], []
    error = 0.0
    for lo in range(0, len(query), 128):
        ranking = score(query[lo:lo+128], gallery).argsort(1, descending=True)[:, :cut].cpu()
        hits = (glabels[ranking] == qlabels[lo:lo+len(ranking), None]).float()
        ap = (hits.cumsum(1) / torch.arange(1, cut+1) * hits).sum(1) / hits.sum(1).clamp_min(1)
        precision = hits[:, :precision_k].mean(1)
        ca, cp, _, _ = canonical(torch.tensor([[1., 0.]]), ordered, qlabels[lo:lo+1], glabels[ranking[0]], split)
        error = max(error, abs(float(ca)-float(ap[0])), abs(float(cp)-float(precision[0])))
        aps.append(ap)
        precisions.append(precision)
    assert error < 2e-6
    ap, precision = torch.cat(aps), torch.cat(precisions)
    assert len(ap) == len(qlabels)
    return ap, precision, {'canonical_max_error': error, 'canonical_queries': len(aps)}

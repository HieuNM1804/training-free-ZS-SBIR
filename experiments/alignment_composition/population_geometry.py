"""Label-dependent population geometry, exclusively for diagnosis."""
import torch
from torch.nn.functional import normalize


def centroids(x, labels, classes):
    return torch.stack([x[(labels == c).to(x.device)].mean(0) for c in classes])


def cosine(a, b):
    return float(normalize(a, dim=0) @ normalize(b, dim=0))


def analyze(q, g, qc, gc):
    displacement = qc - gc
    avg = displacement.mean(0)
    unit = normalize(displacement, dim=-1)
    cross = unit @ unit.T
    mask = ~torch.eye(len(qc), device=q.device, dtype=torch.bool)
    return dict(classes=len(qc),
        displacement_mean_norm=float(avg.norm()),
        displacement_mean_individual_norm=float(displacement.norm(dim=-1).mean()),
        displacement_coherence=float(avg.norm()/displacement.norm(dim=-1).mean()),
        displacement_pairwise_cosine=float(cross[mask].mean()),
        fold_displacement_cosine=cosine(displacement[::2].mean(0), displacement[1::2].mean(0)),
        query_marginal_balanced_cosine=cosine(q.mean(0), qc.mean(0)),
        gallery_marginal_balanced_cosine=cosine(g.mean(0), gc.mean(0)),
        query_class_mean_norm=float(qc.norm(dim=-1).mean()),
        gallery_class_mean_norm=float(gc.norm(dim=-1).mean()))

"""Compare photo concept evidence with and without a fixed vocabulary partition."""
from dataclasses import dataclass

import torch
from torch.nn.functional import normalize

BASELINE_BETA = 30.0
K = 8


@dataclass
class PhotoEvidence:
    logits: torch.Tensor
    log_partition: torch.Tensor

    @classmethod
    def encode(cls, photos, photo_text, pretrained_scale):
        logits = pretrained_scale * (normalize(photos.double(), dim=-1) @ photo_text.T)
        return cls(logits, logits.logsumexp(dim=-1))


def sketch_logits(model, sketches):
    query = normalize(sketches.double(), dim=-1)
    query = normalize(query - (query @ model.domain) @ model.domain.T, dim=-1)
    query = normalize(query - (query @ model.common) @ model.common.T, dim=-1)
    return BASELINE_BETA * (normalize((query @ model.input_basis) * model.input_scale, dim=-1) @ model.atoms.T)


def score_block(source_logits, photo_evidence):
    """Every pair's score depends only on its sketch, photo, and fixed public text."""
    values, indices = source_logits.topk(K, dim=-1)
    log_weights = values.log_softmax(dim=-1)
    selected = photo_evidence.logits.T[indices].transpose(1, 2)
    joint = (selected + log_weights[:, None, :]).logsumexp(dim=-1)
    in_support = selected.logsumexp(dim=-1)
    partition = photo_evidence.log_partition
    within_support = joint - in_support
    support_mass = in_support - partition
    full_source = source_logits.softmax(dim=-1) @ (photo_evidence.logits - partition[:, None]).exp().T
    return indices, {
        "native_text_mean": (selected * log_weights.exp()[:, None, :]).sum(-1),
        "unnormalized_mixture": joint,
        "selected_concept_normalization": within_support,
        "all_concept_normalization": joint - partition,
        "all_concepts_both_modalities": full_source,
    }, support_mass

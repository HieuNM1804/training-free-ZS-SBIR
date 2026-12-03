"""Use generic and specific CLIP responses to infer the probability of a text group."""
import math

import torch


def group_posterior(scope, anchor_logits, word_logits):
    """Marginalize an equal prior on the generic name and the set of alternatives."""
    group_logits = anchor_logits.clone()
    for anchors, alternatives, size in scope.groups:
        detail = word_logits[:, alternatives].double().logsumexp(-1) - math.log(size)
        group_logits[:, anchors] = torch.logaddexp(anchor_logits[:, anchors], detail) - math.log(2)
    return group_logits.softmax(-1)

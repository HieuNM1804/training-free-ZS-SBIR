"""Marginalize whether both views specify a fine concept within a public text group."""
import math

import torch


class Scope:
    def __init__(self, partition):
        self.groups = []
        for rows, members, count in partition.groups:
            if count == 1:
                continue
            children = members[members != rows[:, None]].reshape(len(rows), count - 1)
            self.groups.append((rows, children, count - 1))

    def represent(self, anchors, logits, equal_scope_prior):
        """Return anchor mass with detailed scope, and its weighted child posterior."""
        child_features = torch.zeros_like(logits)
        detailed_mass = torch.zeros_like(anchors)
        for rows, children, count in self.groups:
            child_logits = logits[:, children]
            summary = child_logits.logsumexp(-1)
            if equal_scope_prior:
                summary = summary - math.log(count)
            scope_probability = (summary - logits[:, rows]).sigmoid()
            chosen = scope_probability * anchors[:, rows]
            detailed_mass[:, rows] = chosen
            child_features[:, children] = chosen[:, :, None] * child_logits.softmax(-1) * math.sqrt(count)
        return detailed_mass, child_features


def match(coarse_score, sketch_detail, photo_detail, sketch_children, photo_children):
    """Compute the expected agreement factor over coarse and detailed scope."""
    uncertain_scope = coarse_score - (sketch_detail @ photo_detail.T).double()
    agreement_at_detail = sketch_children @ photo_children.T
    return uncertain_scope + agreement_at_detail.double()

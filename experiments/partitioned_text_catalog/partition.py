"""A fixed semantic partition with posterior masses preserved at the 601 anchors."""
import torch


class Partition:
    def __init__(self, assignments, anchors):
        self.assignments = assignments
        self.sizes = torch.bincount(assignments, minlength=anchors)
        assert (self.sizes > 0).all()
        order = assignments.argsort(stable=True)
        bins = order.split(self.sizes.tolist())
        self.groups = []
        for count in sorted(set(self.sizes.tolist())):
            indices = [i for i, bucket in enumerate(bins) if len(bucket) == count]
            members = torch.stack([bins[i] for i in indices])
            self.groups.append((torch.tensor(indices, device=assignments.device), members, count))

    def represent(self, anchor_posterior, child_logits):
        dense = torch.empty_like(child_logits)
        for rows, columns, count in self.groups:
            probabilities = child_logits[:, columns].softmax(-1)
            joint = anchor_posterior[:, rows, None] * probabilities
            dense[:, columns] = joint * count ** .5
        return dense

    def check_marginal(self, anchor, expanded):
        recovered = torch.stack([
            expanded[:, self.assignments == i].sum(-1) / int(size) ** .5
            for i, size in enumerate(self.sizes.tolist())
        ], dim=-1)
        return float((recovered - anchor).abs().max())

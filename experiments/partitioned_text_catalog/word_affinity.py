"""Use agreement between the two public prompt geometries to pair nearby words."""
import torch


def mutual_word_pairs(scope, source, photo):
    """Pair reciprocal nearest words whose similarity exceeds their anchor similarity."""
    pairs, controls = [], []
    permutation = torch.Generator().manual_seed(20261204)
    for anchors, members, size in scope.groups:
        if size < 2:
            continue
        positions = torch.arange(size, device=members.device)
        for anchor, indices in zip(anchors, members):
            advantages = []
            for text in (source, photo):
                words = text[indices]
                anchor_sim = words @ text[anchor]
                relative_to_anchor = torch.maximum(anchor_sim[:, None], anchor_sim[None, :])
                advantages.append(words @ words.T - relative_to_anchor)
            eligible = torch.minimum(*advantages)
            eligible.fill_diagonal_(-torch.inf)
            support, neighbor = eligible.max(1)
            keep = (positions < neighbor) & (neighbor[neighbor] == positions) & (support > 0)
            members_left, members_right = positions[keep], neighbor[keep]
            pairs.append(torch.stack((indices[members_left], indices[members_right]), dim=1))
            shuffled = indices[torch.randperm(size, generator=permutation).to(indices.device)]
            controls.append(torch.stack((shuffled[members_left], shuffled[members_right]), dim=1))
    return {'paired_words': torch.cat(pairs), 'shuffled_pairs': torch.cat(controls)}


def pair_correction(sketch_features, photo_differences, pairs):
    """Remove differences that are internal to each of the designated word pairs."""
    left, right = pairs.T
    sketch_differences = sketch_features[:, left] - sketch_features[:, right]
    return -.5 * (sketch_differences @ photo_differences.T).double()

"""Construct public choice sets from paired templates and index their within-set choices."""

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch.nn.functional import normalize


def balanced_menus(points, count, seed=42, random_only=False):
    points = np.asarray(points, dtype=np.float64)
    n = len(points)
    slots = np.concatenate([np.full(len(xs), g) for g, xs in enumerate(np.array_split(np.arange(n), count))])
    rng = np.random.default_rng(seed)
    assignment = slots[rng.permutation(n)]
    if count == 1 or random_only:
        return assignment
    previous = np.inf
    for _ in range(80):
        centers = np.stack([points[assignment == i].mean(0) for i in range(count)])
        cost = (points*points).sum(1)[:,None] + (centers*centers).sum(1) - 2*points@centers.T
        rows, destinations = linear_sum_assignment(cost[:, slots])
        updated = np.empty(n, dtype=np.int64)
        updated[rows] = slots[destinations]
        objective = float(cost[rows, updated[rows]].sum())
        if objective > previous + 1e-10:
            raise ValueError("A balanced assignment increased the objective")
        if np.array_equal(updated, assignment):
            return assignment
        assignment, previous = updated, objective
    return assignment


def visual_populations(photos, count, seed):
    x = normalize(photos.double(), dim=1)
    init = np.random.default_rng(seed).permutation(len(x))[:count]
    centers = x[init]
    previous = None
    for _ in range(60):
        score = x @ centers.T
        labels = score.argmax(1)
        if previous is not None and torch.equal(labels, previous):
            break
        member = torch.nn.functional.one_hot(labels,count).T.to(x)
        sizes = member.sum(1)
        sums = member @ x
        missing = torch.nonzero(sizes==0).flatten()
        if len(missing):
            # Farthest observed photos supply deterministic replacements for empty prototypes.
            chosen = score.max(1).values.argsort(stable=True)[:len(missing)]
            sums[missing] = x[chosen]
        centers = normalize(sums, dim=1)
        previous = labels
    labels = (x @ centers.T).argmax(1)
    member = torch.nn.functional.one_hot(labels,count).T.to(x)
    populated = member.sum(1)>0
    return centers[populated], member[populated]


def class_reports(photo_logits, member, sets):
    """Verify the exposure covariance explaining the difference between the two conditioning orders."""
    n = member.sum(1)
    conditional, pooled = [], []
    diagnostics = []
    full = photo_logits.double().softmax(1)
    mean = (member @ full)/n[:,None]
    for words in sets:
        r = photo_logits[:,words].double().softmax(1)
        change_first = (member @ r)/n[:,None]
        change_last = mean[:,words]/mean[:,words].sum(1,keepdim=True)
        exposure = full[:,words].sum(1,keepdim=True)
        avg_exposure = (member @ exposure)/n[:,None]
        covariance = (member @ (r*exposure))/n[:,None] - change_first*avg_exposure
        error = (change_last-change_first-covariance/avg_exposure).abs().max().item()
        if error>1e-10:
            raise ValueError(f"Wrong conditioning/exposure decomposition: {error}")
        conditional.append(change_first)
        pooled.append(change_last)
        diagnostics.append(float((n/n.sum()) @ (.5*(change_first-change_last).abs().sum(1))))
    return conditional, pooled, diagnostics


def class_evidence(x, flipped, sets, report):
    """Marginalize each menu response under the same hypothesized visual population."""
    values = None
    for words, theta in zip(sets,report,strict=True):
        choices = (x[:,words].double().softmax(1)+flipped[:,words].double().softmax(1))/2
        value = (choices @ theta.T).log()
        values = value if values is None else values+value
    return values


def query_bayes_factor(log_likelihood, prior, photo_posterior):
    """Compare a shared population with independent draws from the same gallery prior."""
    shifted = (log_likelihood-log_likelihood.max(1,keepdim=True).values).exp()
    return (shifted @ photo_posterior.T)/(shifted @ prior)[:,None]


def odds_rms(change, sets):
    """Exact RMS change of the log odds of two distinct words from the same menu."""
    total, pairs = torch.zeros(len(change),device=change.device,dtype=torch.float64),0
    for words in sets:
        z = change[:,words].double()
        total += len(words)*(z-z.mean(1,keepdim=True)).square().sum(1)
        pairs += len(words)*(len(words)-1)//2
    return (total/pairs).sqrt()

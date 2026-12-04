"""Choose one text-to-RGB query by its measured retrieval utility on public text."""
import hashlib

import torch
from torch.nn.functional import normalize

from public_tasks import average_precision, inverse_ranks, source_geometry


def frequency_permutation(counts, term_ids):
    groups = {}
    for i, count in enumerate(counts.cpu().tolist()):
        groups.setdefault(count, []).append(i)
    mapping = list(range(len(counts)))
    public_ids = term_ids.cpu().tolist()
    for group in groups.values():
        order = sorted(group, key=lambda i: hashlib.sha256(f'proxy-control:{public_ids[i]}'.encode()).digest())
        for i, j in zip(order, order[1:] + order[:1]):
            mapping[i] = j
    mapping = torch.tensor(mapping, device=counts.device)
    assert counts[mapping].equal(counts) and mapping.unique().numel() == len(counts)
    return mapping


def fine_hypotheses(u, selected_atoms, fine, permutation):
    basis, values, _ = torch.linalg.svd(selected_atoms.mT.contiguous(), full_matrices=False)
    cutoff = values[:, :1] * selected_atoms.size(-1) * torch.finfo(u.dtype).eps
    basis = basis * (values > cutoff)[:, None]
    visible = ((u[:, None] @ basis) @ basis.mT).squeeze(1)
    reverse = 2 * visible - u
    numerator_error = float(((u - reverse)[:, None] @ selected_atoms.mT).abs().max())
    norm_error = float((u.norm(dim=-1) - reverse.norm(dim=-1)).abs().max())
    assert max(numerator_error, norm_error) < 1e-10
    primary_scores, proposed = (u @ fine.T).topk(8)
    ids = {'full': proposed, 'parallel': (visible @ fine.T).topk(8).indices,
           'reflected': (reverse @ fine.T).topk(8).indices, 'permuted': permutation[proposed]}
    return ids, (30 * primary_scores).softmax(1), max(numerator_error, norm_error)


def baseline_task_AP(queries, public, witnesses):
    rank = inverse_ranks(queries, public.captions)
    counts = public.counts[witnesses]
    docs = public.positions[witnesses, :int(counts.max())].long()
    rows = torch.arange(len(queries), device=rank.device)[:, None, None]
    return average_precision(rank[rows, docs.clamp_min(0)], counts, public.captions.size(0))


def action_choice(values, origin, weights, words=None, robust=True):
    """values contains [sketch, witness, possible singleton]. -1 denotes the baseline action."""
    delta = values - origin[:, :, None]
    expected_gain = (delta * weights[:, :, None]).sum(1)
    if robust:
        expected_gain = expected_gain.masked_fill((delta < 0).any(1), -torch.inf)
    gain, index = expected_gain.max(1)
    if words is not None:
        index = words.gather(1, index[:, None]).squeeze(1)
    return torch.where(gain > 0, index, -1)


def nondominated(values, origin):
    tasks = torch.cat((origin[:, :, None], values), dim=-1)
    diff = tasks[:, :, :, None] - tasks[:, :, None, :]
    dominates = (diff >= 0).all(1) & (diff > 0).any(1)
    possible = ~dominates.any(1)
    possible[:, 0] = True  # The original query can always be retained.
    return possible


def choose_queries(base, public, anchors, sketches, reference_queries, permutation):
    u = source_geometry(sketches, base)
    values, coarse = (u @ base.atoms.T).topk(8)
    coarse_weights = (30 * values).softmax(1)
    origin = (base.target[coarse] * coarse_weights[:, :, None]).sum(1)
    reconstructed = normalize(((origin @ base.output_basis) * base.output_scale) @ base.output_basis.T, dim=-1).float()
    replay = float((reconstructed - reference_queries).abs().max())
    assert replay < 1e-7, replay
    witnesses, weights, error = fine_hypotheses(u, base.atoms[coarse], public.fine_source, permutation)
    names = list(witnesses)
    baseline_AP = baseline_task_AP(reference_queries, public, torch.cat([witnesses[n] for n in names], 1))
    chunks = dict(zip(names, baseline_AP.split(8, dim=1)))
    actions, scores, auxiliary = {}, {}, {}
    for name, terms in witnesses.items():
        table = public.singleton_AP.T[terms]
        original = chunks[name]
        actions[name] = action_choice(table, original, weights)
        if name == 'full':
            support = coarse[:, None].expand(-1, terms.size(1), -1)
            within = table.gather(2, support)
            scores['proxy'] = (within * weights[:, :, None]).sum(1)
            auxiliary['public_origin_AP'] = original
            actions['within_eight'] = action_choice(within, original, weights, coarse)
            actions['expected_only'] = action_choice(table, original, weights, robust=False)
            actions['within_expected'] = action_choice(within, original, weights, coarse, robust=False)
            means = public.positive_means[terms]
            positive = (means @ anchors.T).double()
            positive_origin = (means * reference_queries[:, None]).sum(2).double()
            actions['positive_similarity'] = action_choice(positive, positive_origin, weights)
            scores['positive_similarity'] = (positive.gather(2, support) * weights[:, :, None]).sum(1)
            single_value, single_word = table.max(2)
            auxiliary['witness_winners'] = torch.where(single_value > original, single_word, -1)
            auxiliary['pareto_possible'] = nondominated(within, original)
            chosen_value = table.gather(2, actions['full'].clamp_min(0)[:, None, None].expand(-1, 8, 1)).squeeze(2)
            expected = torch.where(actions['full'][:, None] >= 0, chosen_value - original, 0.)
            assert expected.min() >= 0
            auxiliary['min_gain'] = expected.amin(1)
            auxiliary['mean_gain'] = (expected * weights).sum(1)
        elif name == 'permuted':
            selected = table.gather(2, coarse[:, None].expand(-1, 8, -1))
            scores['shuffled'] = (selected * weights[:, :, None]).sum(1)
    actions['same_switch_top1'] = torch.where(actions['full'] >= 0, coarse[:, 0], -1)
    actions['native_top1'] = coarse[:, 0]
    actions['baseline'] = torch.full_like(coarse[:, 0], -1)
    scores['calibrated'] = values
    evidence = {'ids': coarse, 'witnesses': witnesses['full'], 'fine_weights': weights,
                'unshuffled_control_mass': (weights * (witnesses['full'] == witnesses['permuted'])).sum(1),
                **auxiliary}
    return actions, scores, evidence, {'baseline_replay': replay, 'selected_logit_reflection_error': error}

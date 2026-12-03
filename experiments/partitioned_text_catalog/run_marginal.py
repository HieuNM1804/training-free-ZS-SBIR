"""Factorial benchmark of fine-word contributions to sketch and photo group probabilities."""
from pathlib import Path
from types import SimpleNamespace
import json
import re
import sys
import time

import torch
from torch.nn.functional import normalize

import reference_query as reference
from branch_evidence import group_posterior
from calibration import entropy, entropy_matched_posterior
from competition import PhotoEvidence, sketch_logits
from partition import Partition
from run_scope import CATALOG, sha
from scope import Scope, match
from score_metrics import score_metrics


OUT = Path(__file__).resolve().parent
PRIOR = reference.P / 'conditional-catalog-scope-v1'
ARMS = {
    'fixed': ('fixed', 'fixed'),
    'marginal_sketch': ('marginal', 'fixed'),
    'marginal_photo': ('fixed', 'marginal'),
    'marginal_both': ('marginal', 'marginal'),
}


def check_marginal(scope, partition, anchor_logits, word_logits):
    ids = partition.assignments
    sizes = partition.sizes[ids] - 1
    num_anchors = len(partition.sizes)
    priors = .5 / sizes.clamp_min(1).double()
    priors[:num_anchors] = torch.where(sizes[:num_anchors] == 0, 1., .5)
    logits = word_logits.double().clone()
    logits[:, :num_anchors] = anchor_logits
    flat = (logits + priors.log()).softmax(-1)
    explicit = torch.zeros_like(anchor_logits).scatter_add_(1, ids.expand_as(flat), flat)
    actual = group_posterior(scope, anchor_logits, word_logits)
    equal = group_posterior(scope, anchor_logits, anchor_logits[:, ids])
    sample = group_posterior(scope, anchor_logits[:1], word_logits[:1])
    checks = dict(flat_replay_error=float((explicit - actual).abs().max()),
                  matching_likelihood_error=float((equal - anchor_logits.softmax(-1)).abs().max()),
                  singleton_error=float((sample - actual[:1]).abs().max()))
    assert max(checks.values()) < 2e-12, checks
    return checks


def represent(scope, partition, fixed, anchor_logits, word_logits, policies, trace):
    posteriors = {'fixed': fixed}
    if 'marginal' in policies or trace is not None:
        posteriors['marginal'] = group_posterior(scope, anchor_logits, word_logits)
    if trace is not None:
        winners = torch.empty_like(fixed, dtype=torch.long)
        for anchors, members, _ in partition.groups:
            rows = members.expand(len(fixed), -1, -1)
            best = word_logits[:, members].argmax(-1, keepdim=True)
            winners[:, anchors] = rows.gather(-1, best).squeeze(-1)
        trace.append(tuple(t.to(device='cpu', dtype=torch.int16) for t in
                           (fixed.topk(8).indices, posteriors['marginal'].topk(8).indices, winners)))
    return {name: (posteriors[name], *scope.represent(posteriors[name].float(), word_logits, True))
            for name in policies}


def trace_outcomes(split, words, assignments, labels, trace):
    """Match the already computed traces against unique exact names for diagnosis."""
    def normalized(name):
        return re.sub('[^a-z0-9]', '', name.lower())

    by_name = {}
    for index, word in enumerate(words):
        by_name.setdefault(normalized(word), []).append(index)
    classes = json.loads((reference.P / 'sketchy/classes.json').read_text())[split]
    matches = [by_name.get(normalized(name), []) for name in classes]
    class_words = torch.tensor([ids[0] if len(ids) == 1 else -1 for ids in matches])
    exact = class_words[labels]
    covered = exact >= 0
    group = assignments[exact.clamp_min(0)]
    prior_ids, marginal_ids, winners = (torch.cat(parts).long() for parts in zip(*trace))
    before = covered & (prior_ids == group[:, None]).any(1)
    after = covered & (marginal_ids == group[:, None]).any(1)
    correct_word = covered & (winners.gather(1, group[:, None]).squeeze(1) == exact)
    return dict(covered=covered, original=covered & (exact < 601), expanded=exact >= 601,
                correct_word=correct_word, before=before, after=after)


def trace_summary(rows, ap_change=None):
    result = {}
    for cohort in ('covered', 'original', 'expanded'):
        mask = rows[cohort]
        before, after = rows['before'] & mask, rows['after'] & mask
        word = rows['correct_word'] & mask
        limited = word & ~before
        out = dict(count=int(mask.sum()), correct_word_in_group=int(word.sum()),
                   original_top8=int(before.sum()), marginalized_top8=int(after.sum()),
                   supported_but_outside=int(limited.sum()), recovered_supported=int((limited & after).sum()),
                   lost_previously_in_top8=int((before & ~after).sum()))
        if ap_change is not None:
            out['ap_change_supported_outside'] = float(ap_change[limited].mean()) if limited.any() else None
        result[cohort] = out
    return result


def load_assets():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    catalog = json.loads((CATALOG / 'construction.json').read_text())
    bank_file = CATALOG / 'text_bank.pt'
    assert sha(bank_file) == catalog['text_bank_sha256']
    bank = torch.load(bank_file, weights_only=True, map_location='cuda')
    config = json.loads((reference.B / 'config.json').read_text())
    constants_file = reference.B / 'constants.pt'
    assert sha(constants_file) == config['assets']['constants.pt']
    constants = torch.load(constants_file, map_location='cuda', weights_only=True)
    model = SimpleNamespace(**{name: v.double() for name, v in constants.items() if not name.startswith('rotation_')})
    return catalog, bank, model


def evaluate_catalog(split, data, bank, model, partition, arms, with_trace=False, extra_scores=None,
                     diagnostic=None, query_scores=None):
    scope = Scope(partition)
    source_text, photo_text = bank['source'], bank['target']
    source32, photo32 = source_text.float(), photo_text.float()
    photo_scale = bank['photo_scale']
    sketches, photos, labels, photo_labels, _ = data
    sketch_policies = tuple(dict.fromkeys(left for left, _ in arms.values()))
    photo_policies = tuple(dict.fromkeys(right for _, right in arms.values()))
    p = PhotoEvidence.encode(photos, photo_text[:601], photo_scale)
    photo_base = (p.logits - p.log_partition[:, None]).exp()
    unit_photos = normalize(photos.double(), dim=-1).float()
    shapes = ((len(photos), 601), (len(photos), 601), (len(photos), len(photo_text)))
    gallery = {name: tuple(torch.empty(shape, dtype=dtype, device='cuda') for shape, dtype in
                           zip(shapes, (torch.double, torch.float, torch.float)))
               for name in photo_policies}
    photo_trace = [] if with_trace else None
    for lo in range(0, len(photos), 192):
        hi = lo + 192
        words = photo_scale * (unit_photos[lo:hi] @ photo32.T)
        words[:, :601] = p.logits[lo:hi].float()
        if lo == 0:
            checks = {'photo': check_marginal(scope, partition, p.logits[:13], words[:13])}
        features = represent(scope, partition, photo_base[lo:hi], p.logits[lo:hi], words, photo_policies, photo_trace)
        for name, buffers in gallery.items():
            for dst, feature in zip(buffers, features[name]):
                dst[lo:hi] = feature
    del unit_photos, p, photo_base

    evaluate = score_metrics()
    result_batches = {}
    sketch_trace = [] if with_trace else None
    safe_scale = 4 * int(partition.sizes.max()) + 32
    for lo in range(0, len(sketches), 32):
        hi = lo + 32
        visual = normalize(sketches[lo:hi].double(), dim=-1)
        native = visual @ source_text[:601].T
        target = entropy(sketch_logits(model, sketches[lo:hi]))
        coarse, scale = entropy_matched_posterior(native, target, photo_scale)
        anchor_logits = scale[:, None] * native
        words = scale[:, None].float() * (visual.float() @ source32.T)
        words[:, :601] = anchor_logits.float()
        if lo == 0:
            checks['sketch'] = check_marginal(scope, partition, anchor_logits[:7], words[:7])
        query = represent(scope, partition, coarse, anchor_logits, words, sketch_policies, sketch_trace)
        scores = {}
        for name, (left, right) in arms.items():
            q, ds, vs = query[left]
            g, dp, vp = gallery[right]
            scores[name] = match(q @ g.T, ds, dp, vs, vp)
        if extra_scores is not None:
            scores.update(extra_scores(query, gallery, scores))
        if query_scores is not None:
            scores.update(query_scores(query, gallery, word_logits, scores))
        for name, score in scores.items():
            score = score / safe_scale
            assert torch.isfinite(score).all() and float(score.abs().max()) < 1
            ap, precision, map_k, p_k = evaluate(score.cpu(), photos, labels[lo:hi], photo_labels, split)
            result_batches.setdefault(name, []).append((ap, precision))
        if diagnostic is not None:
            diagnostic(query, gallery, scores, labels[lo:hi], photo_labels)
        if lo % 3072 == 0:
            print('EVALUATED', split, min(hi, len(sketches)), flush=True)

    metrics = {name: tuple(torch.cat(components) for components in zip(*batches))
               for name, batches in result_batches.items()}
    return metrics, checks, (map_k, p_k), (sketch_trace, photo_trace)


def summarize_metrics(metrics, base, groups):
    outcomes = {}
    for name, (ap, pr) in metrics.items():
        delta = ap - base
        cohorts = {}
        for i, label in enumerate(('original_name', 'expanded_name_only', 'not_exactly_named')):
            mask = groups == i
            cohorts[label] = dict(count=int(mask.sum()), delta=float(delta[mask].mean()) if mask.any() else None)
        outcomes[name] = dict(mAP=float(ap.mean()), precision=float(pr.mean()), delta=float(delta.mean()), cohorts=cohorts)
    return outcomes


@torch.inference_mode()
def main(split):
    start = time.monotonic()
    official = reference.protocol()
    catalog, bank, model = load_assets()
    partition = Partition(bank['assignments'], 601)
    data = reference.load_split(split)
    sketches, photos, labels, photo_labels, coverage = data
    metrics, checks, (map_k, p_k), (sketch_trace, photo_trace) = evaluate_catalog(
        split, data, bank, model, partition, ARMS, with_trace=True)
    previous = json.loads((PRIOR / f'{split}.json').read_text())
    prior_file = PRIOR / f'{split}-evidence.pt'
    assert sha(prior_file) == previous['evidence_sha256']
    prior = torch.load(prior_file, map_location='cpu', weights_only=True)
    assert prior['labels'].equal(labels) and previous['coverage'] == coverage
    base, precision = prior['metrics']['balanced_branch_prior']
    assert metrics['fixed'][0].equal(base) and metrics['fixed'][1].equal(precision)
    groups = prior['groups']
    outcomes = summarize_metrics(metrics, base, groups)

    path = CATALOG / 'words20k.json'
    assert sha(path) == catalog['vocabulary_sha256']
    names = json.loads(path.read_text())
    assignment = partition.assignments.cpu()
    query_cases = trace_outcomes(split, names, assignment, labels, sketch_trace)
    photo_cases = trace_outcomes(split, names, assignment, photo_labels, photo_trace)
    both = metrics['marginal_both'][0] - base
    interaction = both - (metrics['marginal_sketch'][0] - base) - (metrics['marginal_photo'][0] - base)
    diagnostics = dict(sketch=trace_summary(query_cases, both), photo=trace_summary(photo_cases),
                       sketch_photo_interaction=float(interaction.mean()))
    evidence_file = OUT / f'{split}-evidence.pt'
    torch.save(dict(metrics=metrics, labels=labels, groups=groups, query_cases=query_cases, photo_cases=photo_cases),
               evidence_file)
    result = dict(split=split, results=outcomes, diagnostics=diagnostics, verifies_fixed_reference=True,
                  improves_fixed_reference=outcomes['marginal_both']['delta'] > 0, checks=checks,
                  training=False, gradients=False, inductive_inference=True, augmentation=False,
                  full_benchmark=True, queries=len(sketches), gallery=len(photos), protocol=official, coverage=coverage,
                  map_k=map_k, p_k=p_k, evidence_sha256=sha(evidence_file), seconds=time.monotonic() - start)
    (OUT / f'{split}.json').write_text(json.dumps(result, indent=2))
    print('COMPLETE', split, json.dumps({name: row['mAP'] for name, row in outcomes.items()}), flush=True)


if __name__ == '__main__':
    for split in sys.argv[1:]:
        main(split)

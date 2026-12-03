"""Measure fine-word identity on fixed hard pairs and in full retrieval."""
from pathlib import Path
import json
import sys
import time

import torch

from run_marginal import ARMS, Partition, Scope, evaluate_catalog, load_assets, reference, sha, summarize_metrics
from scope_condition import condition_on_sketch
from word_affinity import mutual_word_pairs, pair_correction


OUT = Path(__file__).resolve().parent
PRIOR = reference.P / 'scope-conditioned-photo-v1'
PAIRS = ('original_hard', 'coarse_matched')
CHANGES = ('neutral_identity', 'paired_words', 'shuffled_pairs')


def pick_pairs(conditional, neutral, relevance):
    assert relevance.any(1).all() and (~relevance).any(1).all()
    positive = conditional.masked_fill(~relevance, -torch.inf).argmax(1)
    negative = conditional.masked_fill(relevance, -torch.inf).argmax(1)
    matched_positive = neutral.masked_fill(~relevance, -torch.inf).argmax(1)
    distance = (neutral - neutral.gather(1, matched_positive[:, None])).abs()
    matched_negative = distance.masked_fill(relevance, torch.inf).argmin(1)
    return torch.stack((positive, negative, matched_positive, matched_negative), dim=-1).reshape(-1, 2, 2)


def pair_evidence(query, gallery, scores, query_labels, photo_labels):
    conditional, neutral = scores['conditional'], scores['neutral_identity']
    relevance = (query_labels[:, None] == photo_labels[None, :]).to(conditional.device)
    pairs = pick_pairs(conditional, neutral, relevance)
    _, q_detail, query_words = query['fixed']
    photo_detail, photo_words = gallery['marginal'][1:]
    contributions = query_words[:, None, None] * photo_words[pairs]
    uniform_overlap = (q_detail[:, None, None] * photo_detail[pairs]).sum(-1).double()
    observed = {name: scores[name].gather(1, pairs.flatten(1)).reshape_as(pairs)
                for name in ('conditional', *CHANGES)}
    residual = observed['conditional'] - observed['neutral_identity']
    explicit = contributions.sum(-1).double() - uniform_overlap
    error = float((residual - explicit).abs().max())
    assert error < 4e-6, error
    return dict(indices=pairs.cpu(), scores={name: score.cpu() for name, score in observed.items()},
                detailed=contributions.sum(-1).cpu(), uniform_overlap=uniform_overlap.cpu(),
                strongest_word=contributions.argmax(-1).cpu(), component_error=error)


def pair_summary(traces, labels):
    profiles = {name: torch.cat([x['scores'][name] for x in traces]) for name in traces[0]['scores']}
    pairs = torch.cat([x['indices'] for x in traces])
    assert len(pairs) == len(labels)
    margins = {name: score[:, :, 0] - score[:, :, 1] for name, score in profiles.items()}
    n = margins['neutral_identity']
    m = margins['conditional']
    report = {}
    for col, display in enumerate(PAIRS):
        win = m[:, col] > 0
        broad = n[:, col] > 0
        def accuracy(success):
            return float(torch.stack([success[labels == label].double().mean() for label in labels.unique()]).mean())
        report[display] = dict(count=len(labels), current_wins=int(win.sum()), scope_only_wins=int(broad.sum()),
                               previous_errors_still_wrong=int((~win & ~broad).sum()),
                               current_classes_mean=accuracy(win), scope_only_classes_mean=accuracy(broad),
                               mean_absolute_scope_margin=float(n[:, col].abs().mean()),
                               repaired_when_identity_removed=int((~win & broad).sum()),
                               harmed_when_identity_removed=int((win & ~broad).sum()),
                               word_identity_margin_positive=int(((m - n)[:, col] > 0).sum()),
                               identity_margin_classes_mean=accuracy((m - n)[:, col] > 0),
                               paired_words_classes_mean=accuracy(margins['paired_words'][:, col] > 0),
                               shuffled_pairs_classes_mean=accuracy(margins['shuffled_pairs'][:, col] > 0))
    result = dict(pairs=pairs, scores=profiles, detailed=torch.cat([v['detailed'] for v in traces]),
                  uniform_overlap=torch.cat([v['uniform_overlap'] for v in traces]),
                  strongest_word=torch.cat([v['strongest_word'] for v in traces]))
    return report, result


def verify_projection(q, p, differences, pairs):
    left, right = pairs.T
    new_q, new_p = q.clone(), p.clone()
    new_q[:, left] = new_q[:, right] = (q[:, left] + q[:, right]) / 2
    new_p[:, left] = new_p[:, right] = (p[:, left] + p[:, right]) / 2
    explicit = (new_q.double() @ new_p.double().T) - (q.double() @ p.double().T)
    fast = pair_correction(q, differences, pairs)
    error = float((explicit - fast).abs().max())
    assert error < 4e-6
    assert torch.count_nonzero(pair_correction(torch.ones_like(q), differences, pairs)) == 0
    return error


@torch.inference_mode()
def main(split):
    started = time.monotonic()
    official = reference.protocol()
    _, bank, model = load_assets()
    data = reference.load_split(split)
    sketches, photos, labels, _, coverage = data
    partition = Partition(bank['assignments'], 601)
    pairings = mutual_word_pairs(Scope(partition), bank['source'], bank['target'])
    counts = []
    for pairs in pairings.values():
        groups = bank['assignments'][pairs]
        assert groups[:, 0].equal(groups[:, 1])
        assert len(pairs) * 2 == int(pairs.unique().numel())
        assert (pairs >= 601).all()
        counts.append(torch.bincount(groups[:, 0], minlength=601))
    assert counts[0].equal(counts[1])
    assert len(pairings['paired_words']) > 0
    check_pairs = {'group_counts_equal': True}
    cached_photo_differences = {}

    def score_words(query, gallery, scores):
        conditional = condition_on_sketch(query, gallery, scores)['conditional']
        coarse, detail, q_words = query['fixed']
        p_words = gallery['marginal'][2]
        neutral = (coarse - detail.double()) @ gallery['fixed'][0].T + detail.double() @ gallery['marginal'][0].T
        adjusted = dict(conditional=conditional, neutral_identity=neutral)
        for name, pairs in pairings.items():
            if name not in cached_photo_differences:
                left, right = pairs.T
                differences = p_words[:, left] - p_words[:, right]
                cached_photo_differences[name] = differences
                check_pairs[name] = verify_projection(q_words[:7], p_words[:7], differences[:7], pairs)
            adjusted[name] = conditional + pair_correction(q_words, cached_photo_differences[name], pairs)
        return adjusted

    traces = []

    def collect(query, gallery, scores, query_labels, photo_labels):
        traces.append(pair_evidence(query, gallery, scores, query_labels, photo_labels))

    arms = {name: ARMS[name] for name in ('fixed', 'marginal_photo')}
    metrics, checks, (map_k, p_k), _ = evaluate_catalog(
        split, data, bank, model, partition, arms, extra_scores=score_words, diagnostic=collect)
    checks['word_pooling'] = check_pairs
    checks['pair_component_error'] = max(v['component_error'] for v in traces)
    old = json.loads((PRIOR / f'{split}.json').read_text())
    path = PRIOR / f'{split}-evidence.pt'
    assert sha(path) == old['evidence_sha256']
    previous = torch.load(path, map_location='cpu', weights_only=True)
    assert previous['labels'].equal(labels) and coverage == old['coverage']
    for name in (*arms, 'conditional'):
        assert all(a.equal(b) for a, b in zip(metrics[name], previous['metrics'][name])), name
    groups = previous['groups']
    outcomes = summarize_metrics(metrics, metrics['conditional'][0], groups)
    summary, pair_records = pair_summary(traces, labels)
    evidence_path = OUT / f'{split}-evidence.pt'
    torch.save(dict(metrics=metrics, labels=labels, groups=groups, pair_records=pair_records,
                    word_pairs={name: members.cpu() for name, members in pairings.items()}), evidence_path)
    row = dict(split=split, results=outcomes, pair_diagnostics=summary, word_pairs=len(pairings['paired_words']),
               groups_with_pairs=int((counts[0] > 0).sum()), checks=checks, references_exact=True,
               training=False, gradients=False, inductive_inference=True, augmentation=False,
               full_benchmark=True, queries=len(sketches), gallery=len(photos), protocol=official, coverage=coverage,
               map_k=map_k, p_k=p_k, evidence_sha256=sha(evidence_path), seconds=time.monotonic() - started)
    (OUT / f'{split}.json').write_text(json.dumps(row, indent=2))
    print('COMPLETE', split, json.dumps({name: score['mAP'] for name, score in outcomes.items()}), flush=True)


if __name__ == '__main__':
    for split in sys.argv[1:]:
        main(split)

"""Benchmark which photo posterior contributes to each scope of a sketch."""
from pathlib import Path
import json
import sys
import time

import torch

from run_marginal import ARMS, Partition, evaluate_catalog, load_assets, reference, sha, summarize_metrics
from scope import match
from scope_condition import condition_on_sketch


OUT = Path(__file__).resolve().parent
PRIOR = reference.P / 'marginal-catalog-evidence-v1'


@torch.inference_mode()
def main(split):
    started = time.monotonic()
    official = reference.protocol()
    _, bank, model = load_assets()
    data = reference.load_split(split)
    sketches, photos, labels, _, coverage = data
    partition = Partition(bank['assignments'], 601)
    arms = {name: ARMS[name] for name in ('fixed', 'marginal_photo')}
    score_checks = {}

    def additional(query, gallery, scores):
        additions = condition_on_sketch(query, gallery, scores)
        if not score_checks:
            q, ds, vs = query['fixed']
            fixed = gallery['fixed'][0]
            full, dp, vp = gallery['marginal']
            generic = (q - ds.double()) @ fixed.T
            detailed = match(ds.double() @ full.T, ds, dp, vs, vp)
            score_checks['explicit_score_error'] = float((additions['conditional'] - generic - detailed).abs().max())
            initial = scores['fixed'] + scores['marginal_photo']
            observed = additions['conditional'] + additions['reversed']
            score_checks['control_sum_error'] = float((initial - observed).abs().max())
            assert max(score_checks.values()) < 2e-12, score_checks
        return additions

    metrics, checks, (map_k, p_k), _ = evaluate_catalog(
        split, data, bank, model, partition, arms, extra_scores=additional)
    checks['pair_score'] = score_checks
    old = json.loads((PRIOR / f'{split}.json').read_text())
    path = PRIOR / f'{split}-evidence.pt'
    assert sha(path) == old['evidence_sha256']
    previous = torch.load(path, map_location='cpu', weights_only=True)
    assert previous['labels'].equal(labels) and coverage == old['coverage']
    for name in arms:
        assert all(a.equal(b) for a, b in zip(metrics[name], previous['metrics'][name]))
    base = metrics['marginal_photo'][0]
    groups = previous['groups']
    rows = summarize_metrics(metrics, base, groups)
    path = OUT / f'{split}-evidence.pt'
    torch.save(dict(metrics=metrics, labels=labels, groups=groups), path)
    output = dict(split=split, results=rows, checks=checks, both_references_exact=True,
                  training=False, gradients=False, inductive_inference=True, augmentation=False,
                  full_benchmark=True, queries=len(sketches), gallery=len(photos), protocol=official, coverage=coverage,
                  map_k=map_k, p_k=p_k, evidence_sha256=sha(path), seconds=time.monotonic() - started)
    (OUT / f'{split}.json').write_text(json.dumps(output, indent=2))
    print('COMPLETE', split, json.dumps({name: row['mAP'] for name, row in rows.items()}), flush=True)


if __name__ == '__main__':
    for split in sys.argv[1:]:
        main(split)

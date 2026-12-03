"""Benchmark the allocation of sketch group evidence within a fixed scope."""
from pathlib import Path
import json
import sys
import time

import torch

from query_scope_mass import check_scope_mass, scope_mass_components, scope_mass_scores
from run_marginal import ARMS, Partition, evaluate_catalog, load_assets, reference, sha, summarize_metrics
from scope_condition import condition_on_sketch


OUT = Path(__file__).resolve().parent
PRIOR = reference.P / 'scope-conditioned-photo-v1'
PRIOR_JOINT = reference.P / 'marginal-catalog-evidence-v1'


def verified_previous(directory, split, coverage, labels):
    record = json.loads((directory / f'{split}.json').read_text())
    path = directory / f'{split}-evidence.pt'
    assert record['coverage'] == coverage and sha(path) == record['evidence_sha256']
    evidence = torch.load(path, map_location='cpu', weights_only=True)
    assert evidence['labels'].equal(labels)
    return evidence


@torch.inference_mode()
def main(split):
    started = time.monotonic()
    official = reference.protocol()
    _, bank, model = load_assets()
    data = reference.load_split(split)
    sketches, photos, labels, _, coverage = data
    partition = Partition(bank['assignments'], 601)
    arms = {name: ARMS[name] for name in ('fixed', 'marginal_photo', 'marginal_both')}
    scope_checks = {}

    def extra_scores(query, gallery, scores):
        conditional = condition_on_sketch(query, gallery, scores)['conditional']
        candidates = scope_mass_scores(query, gallery)
        if not scope_checks:
            scope_checks['fixed_scope_mass_error'] = check_scope_mass(query, scope_mass_components(query))
            original_and_joint = conditional + candidates['reassign_both']
            separate_reallocations = candidates['reassign_generic'] + candidates['reassign_detail']
            scope_checks['paired_sum_error'] = float((original_and_joint - separate_reallocations).abs().max())
            # Summands from the existing detailed term use float32 dot products.
            assert scope_checks['paired_sum_error'] < 3e-7
        return dict(conditional=conditional, **candidates)

    metrics, checks, (map_k, p_k), _ = evaluate_catalog(
        split, data, bank, model, partition, arms, extra_scores=extra_scores)
    checks['redistribution'] = scope_checks
    prior = verified_previous(PRIOR, split, coverage, labels)
    joint = verified_previous(PRIOR_JOINT, split, coverage, labels)
    for name in ('fixed', 'marginal_photo', 'conditional'):
        assert all(a.equal(b) for a, b in zip(metrics[name], prior['metrics'][name])), name
    assert all(a.equal(b) for a, b in zip(metrics['marginal_both'], joint['metrics']['marginal_both']))
    groups = prior['groups']
    rows = summarize_metrics(metrics, prior['metrics']['conditional'][0], groups)
    path = OUT / f'{split}-evidence.pt'
    torch.save(dict(metrics=metrics, labels=labels, groups=groups), path)
    output = dict(split=split, results=rows, checks=checks, references_exact=True,
                  training=False, gradients=False, inductive_inference=True, augmentation=False,
                  full_benchmark=True, queries=len(sketches), gallery=len(photos), protocol=official, coverage=coverage,
                  map_k=map_k, p_k=p_k, evidence_sha256=sha(path), seconds=time.monotonic() - started)
    (OUT / f'{split}.json').write_text(json.dumps(output, indent=2))
    print('COMPLETE', split, json.dumps({name: row['mAP'] for name, row in rows.items()}), flush=True)


if __name__ == '__main__':
    for split in sys.argv[1:]:
        main(split)

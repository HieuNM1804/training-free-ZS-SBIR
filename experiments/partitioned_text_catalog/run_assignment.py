"""Test shared group alignment while holding the two-view scoring rule fixed."""
from pathlib import Path
import json
import sys
import time

import torch

from run_marginal import ARMS, Partition, evaluate_catalog, load_assets, reference, sha, summarize_metrics


OUT = Path(__file__).resolve().parent
AUDIT = reference.P / 'cross-prompt-group-assignment-v1'
PRIOR = reference.P / 'marginal-catalog-evidence-v1'
POLICIES = ('sketch', 'photo', 'shared')


@torch.inference_mode()
def main(split):
    started = time.monotonic()
    official = reference.protocol()
    catalog, bank, model = load_assets()
    data = reference.load_split(split)
    sketches, photos, labels, _, coverage = data
    audit = json.loads((AUDIT / 'summary.json').read_text())
    path = AUDIT / 'assignments.pt'
    assert sha(path) == audit['assignments_sha256']
    assert audit['assets']['text_bank'] == catalog['text_bank_sha256']
    assert audit['assets']['vocabulary'] == catalog['vocabulary_sha256']
    assigned = torch.load(path, map_location='cuda', weights_only=True)['assigned']
    assert assigned.shape == (catalog['words'], len(POLICIES))
    assert assigned[:, 1].equal(bank['assignments'])

    old = json.loads((PRIOR / f'{split}.json').read_text())
    path = PRIOR / f'{split}-evidence.pt'
    assert sha(path) == old['evidence_sha256']
    previous = torch.load(path, map_location='cpu', weights_only=True)
    assert previous['labels'].equal(labels) and coverage == old['coverage']
    base, base_precision = previous['metrics']['marginal_photo']
    groups = previous['groups']
    metrics, checks = {}, {}
    for policy, assignments in zip(POLICIES, assigned.T):
        print('ASSIGNMENT', split, policy, flush=True)
        partition = Partition(assignments, 601)
        arm = {policy: ARMS['marginal_photo']}
        result, checks[policy], (map_k, p_k), _ = evaluate_catalog(split, data, bank, model, partition, arm)
        metrics.update(result)
        print('ARM_COMPLETE', split, policy, float(metrics[policy][0].mean()), flush=True)
        if policy == 'photo':
            assert metrics[policy][0].equal(base) and metrics[policy][1].equal(base_precision)
    rows = summarize_metrics(metrics, base, groups)
    path = OUT / f'{split}-evidence.pt'
    torch.save(dict(metrics=metrics, labels=labels, groups=groups), path)
    output = dict(split=split, results=rows, checks=checks, exact_per_query_reference=True,
                  training=False, gradients=False, inductive_inference=True, augmentation=False,
                  full_benchmark=True, queries=len(sketches), gallery=len(photos), protocol=official, coverage=coverage,
                  map_k=map_k, p_k=p_k, evidence_sha256=sha(path), assignment_sha256=audit['assignments_sha256'],
                  seconds=time.monotonic() - started)
    (OUT / f'{split}.json').write_text(json.dumps(output, indent=2))
    print('COMPLETE', split, json.dumps({name: row['mAP'] for name, row in rows.items()}), flush=True)


if __name__ == '__main__':
    for split in sys.argv[1:]:
        main(split)

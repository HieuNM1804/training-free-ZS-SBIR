"""Compute descriptive oracle headroom for choosing between two fixed scoring rules."""
from pathlib import Path
import hashlib
import json

import torch


ROOT = Path('/kaggle/working/clip-rank')
RESULTS = ROOT / 'role-corrected-scope-v1'
PAIRS = ROOT / 'fine-word-identity-v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(folder, split):
    row = json.loads((folder / f'{split}.json').read_text())
    path = folder / f'{split}-evidence.pt'
    assert sha(path) == row['evidence_sha256']
    return row, torch.load(path, weights_only=True, map_location='cpu')


def summary(base, changed, mask):
    difference = (changed - base)[mask]
    return dict(count=len(difference), increases=int((difference > 0).sum()), decreases=int((difference < 0).sum()),
                change=float(difference.mean()), selector_gain_limit=float(difference.clamp_min(0).mean()),
                selector_mAP_limit=float(torch.maximum(base, changed)[mask].mean()))


def main():
    splits = {}
    for split in ('sketchy_1', 'sketchy_2', 'tuberlin'):
        current, measured = load(RESULTS, split)
        previous, paired = load(PAIRS, split)
        assert current['coverage'] == previous['coverage'] and measured['labels'].equal(paired['labels'])
        records = paired['pair_records']['scores']
        margin = records['conditional'][:, 0, 0] - records['conditional'][:, 0, 1]
        scope_margin = records['neutral_identity'][:, 0, 0] - records['neutral_identity'][:, 0, 1]
        wrong = margin <= 0
        both = wrong & (scope_margin <= 0) & ((margin - scope_margin) <= 0)
        cohorts = dict(all_queries=torch.ones_like(wrong), both_terms_wrong=both, other_queries=~both)
        reference = measured['metrics']['conditional'][0]
        assert reference.equal(paired['metrics']['conditional'][0])
        outcomes = {}
        for variant in ('shape_contrast', 'permuted_contrast', 'texture_contrast'):
            altered = measured['metrics'][variant][0]
            outcomes[variant] = {name: summary(reference, altered, mask) for name, mask in cohorts.items()}
        splits[split] = dict(reference_mAP=float(reference.mean()), alternatives=outcomes)
    output = dict(splits=splits, diagnostics_only=True,
                  oracle_selects_by='per-query ground-truth average precision',
                  scope='Upper bound for a binary per-query choice between the original and one variant.')
    path = RESULTS / 'selector-feasibility.json'
    path.write_text(json.dumps(output, indent=2))
    print('VERIFIED', sha(path))
    for split, result in splits.items():
        print(split, result['alternatives']['shape_contrast'])


if __name__ == '__main__':
    main()

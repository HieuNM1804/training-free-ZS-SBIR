"""Audit whether a fixed hard pair is repairable by scaling fine identity evidence."""
from pathlib import Path
import hashlib
import json

import torch


OUT = Path('/kaggle/working/clip-rank/fine-word-identity-v1')


def diagnose(scores):
    conditional = scores['conditional']
    neutral = scores['neutral_identity']
    coarse = neutral[..., 0] - neutral[..., 1]
    total = conditional[..., 0] - conditional[..., 1]
    detail = total - coarse
    wrong = total[:, 0] <= 0
    broad, fine = coarse[wrong, 0], detail[wrong, 0]
    impossible = (broad <= 0) & (fine <= 0)
    suppress = broad > 0
    amplify = fine > 0
    assert torch.all(impossible.to(torch.int) + suppress.to(torch.int) + amplify.to(torch.int) == 1)
    needed = -broad[amplify] / fine[amplify]
    assert (needed >= 1).all()
    matched = neutral[:, 1]
    relative_gap = coarse[:, 1].abs() / matched.abs().sum(-1).clamp_min(1e-15)
    closeness_order = relative_gap.argsort(stable=True)
    by_closeness = []
    for block in closeness_order.tensor_split(10):
        by_closeness.append(dict(count=len(block), max_relative_gap=float(relative_gap[block].max()),
                                 fine_margin_positive=int((detail[block, 1] > 0).sum()),
                                 scope_only_wins=int((coarse[block, 1] > 0).sum()),
                                 conditional_wins=int((total[block, 1] > 0).sum())))
    return dict(wrong=int(wrong.sum()), impossible_nonnegative_scale=int(impossible.sum()),
                reducible_by_suppressing=int(suppress.sum()), reducible_by_amplifying=int(amplify.sum()),
                minimum_amplification_median=float(needed.median()) if len(needed) else None,
                minimum_amplification_p90=float(needed.quantile(.9)) if len(needed) else None,
                scope_matched_deciles=by_closeness)


def main():
    outcomes = {}
    for split in ('sketchy_1', 'sketchy_2', 'tuberlin'):
        report = json.loads((OUT / f'{split}.json').read_text())
        evidence = OUT / f'{split}-evidence.pt'
        assert hashlib.sha256(evidence.read_bytes()).hexdigest() == report['evidence_sha256']
        before = torch.load(evidence, weights_only=True, map_location='cpu')
        row = diagnose(before['pair_records']['scores'])
        known = report['pair_diagnostics']['original_hard']
        assert row['wrong'] == report['queries'] - known['current_wins']
        assert row['reducible_by_suppressing'] == known['repaired_when_identity_removed']
        outcomes[split] = row
    payload = dict(source='fine-word-identity-v1', results=outcomes, diagnostics_only=True,
                   criterion='Positive minus negative margin must be strictly positive for the fixed pair.')
    path = OUT / 'scale-feasibility.json'
    path.write_text(json.dumps(payload, indent=2))
    print('VERIFIED', hashlib.sha256(path.read_bytes()).hexdigest())
    for split, row in outcomes.items():
        print(split, {k: v for k, v in row.items() if k != 'scope_matched_deciles'}, row['scope_matched_deciles'][0])


if __name__ == '__main__':
    main()

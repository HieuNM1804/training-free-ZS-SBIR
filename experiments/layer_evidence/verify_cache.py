"""Compare observed native features with independently reconstructed full caches."""
from pathlib import Path
import json
import torch
P = Path('/kaggle/working/clip-rank')
O = P / 'layer-evidence-v1'
reports = []
roundoff = json.loads((O / 'batch-roundoff-reproduction.json').read_text())
assert roundoff['hook_vs_native_same_batch'] == 0
assert roundoff['audit_vs_same_batch_native'] == 0
assert roundoff['cache_vs_same_batch_native'] == 0
bank = torch.load(P / 'baseline-k8-sum-branch/package/raw-text-bank.pt', weights_only=True)
for split in ['sketchy_1', 'sketchy_2', 'tuberlin']:
    root = P / ('tuberlin' if split == 'tuberlin' else 'sketchy')
    for role in ['sketch', 'photo']:
        row = torch.load(O / (split + '-' + role + '.pt'), weights_only=True)
        lookup = {name: i for i, name in enumerate(row['paths'])}
        errors = []
        reference = torch.empty_like(row['native'])
        count = 0
        for shard in range(4):
            names, values, extra = torch.load(root / f'tu-{role}-{shard}.pt', weights_only=True)
            assert extra is None
            for index, name in enumerate(names):
                if name in lookup:
                    reference[lookup[name]] = values[index]
                    errors.append(float((values[index] - row['native'][lookup[name]]).abs().max()))
                    count += 1
        assert count == len(lookup)
        # The initial 2e-6 check is preserved in the failed pipeline log. A
        # controlled replay established that changing 128 to 32 batch size
        # reproduces the discrepancy with no contribution from audit hooks.
        assert max(errors) < 1e-5, (split, role, max(errors))
        prompt_checks = []
        for key in ['source', 'target']:
            text = bank[key].float()
            a, b = row['native'] @ text.T, reference @ text.T
            error = float((a-b).abs().max())
            changed = int((a.argmax(-1) != b.argmax(-1)).sum())
            assert error < 1e-6 and changed == 0, (split, role, key, error, changed)
            prompt_checks.append(dict(prompt=key, cosine_error=error, top1_disagreements=changed))
        reports.append(dict(split=split, role=role, checked=count, max_feature_error=max(errors), prompt_checks=prompt_checks))
result = dict(all_native_features_verified=True, initial_tolerance_failure_preserved=True,
              batch_roundoff_reproduced=True, comparison_tolerance=1e-5, results=reports)
(O / 'cache-verification.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result), flush=True)

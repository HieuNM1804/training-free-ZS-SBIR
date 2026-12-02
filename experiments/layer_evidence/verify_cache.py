"""Compare observed native features with independently reconstructed full caches."""
from pathlib import Path
import json
import torch
P = Path('/kaggle/working/clip-rank')
O = P / 'layer-evidence-v1'
reports = []
for split in ['sketchy_1', 'sketchy_2', 'tuberlin']:
    root = P / ('tuberlin' if split == 'tuberlin' else 'sketchy')
    for role in ['sketch', 'photo']:
        row = torch.load(O / (split + '-' + role + '.pt'), weights_only=True)
        lookup = {name: i for i, name in enumerate(row['paths'])}
        errors = []
        count = 0
        for shard in range(4):
            names, values, extra = torch.load(root / f'tu-{role}-{shard}.pt', weights_only=True)
            assert extra is None
            for index, name in enumerate(names):
                if name in lookup:
                    errors.append(float((values[index] - row['native'][lookup[name]]).abs().max()))
                    count += 1
        assert count == len(lookup)
        assert max(errors) < 2e-6, (split, role, max(errors))
        reports.append(dict(split=split, role=role, checked=count, max_feature_error=max(errors)))
result = dict(all_native_features_verified=True, results=reports)
(O / 'cache-verification.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result), flush=True)

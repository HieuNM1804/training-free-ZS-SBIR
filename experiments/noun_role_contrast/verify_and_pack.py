from pathlib import Path
import hashlib
import json
import zipfile

import numpy as np
import torch

root = Path('/kaggle/working/clip-rank')
work = root / 'noun-role-contrast-v1'
launch = json.loads((work/'launch.json').read_text())
revision = json.loads((work/'revision.json').read_text())
assert launch['commit'] == revision['source_commit']
for index, job in enumerate(launch['jobs']):
    finished = json.loads((work/f'worker-{index}.json').read_text())
    assert finished == {'returncode': 0, 'splits': job['splits']}, finished
    process = Path('/proc') / str(job['pid']) / 'stat'
    assert not process.is_file() or process.read_text().split()[2] == 'Z'

source = json.loads((work/'source-manifest.json').read_text())
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
for name, checksum in source.items():
    assert sha(root/name) == checksum, name
conditions = ('baseline', 'always_swap', 'native_noun', 'noun_order', 'shape_verb_raw',
              'shape_verb', 'shape_adjective')
verified = {}
for split, lengths in {'sketchy_1': (14179, 17100, 0, 100), 'sketchy_2': (12694, 12552, 200, 200),
                       'tuberlin': (2130, 27262, 0, 100)}.items():
    total, gallery, map_k, p_k = lengths
    report = json.loads((work/f'{split}.json').read_text())
    assert (report['total_queries'], report['gallery'], report['map_k'], report['p_k']) == lengths
    assert report['sampled_queries'] == 1024 and not report['full_benchmark']
    assert report['reference'] == 'beta30-text-baseline-v1'
    assert report['score'] == 'text_query_cosine_with_native_rgb'
    assert all(not report[name] for name in ('training', 'gradients', 'augmentation', 'prompt_average'))
    assert report['checks']['all_token_multisets_equal'] and report['checks']['baseline_replay_error'] < 1e-7
    evidence = work/f'{split}-evidence.pt'
    assert sha(evidence) == report['evidence_sha256']
    a = torch.load(evidence, map_location='cpu', weights_only=True)
    positions = a['indices'].numpy()
    expected = sorted(range(total), key=lambda i:
                      hashlib.sha256(f'noun-role-contrast-v1:{split}:{i}'.encode()).digest())[:1024]
    assert np.array_equal(positions, expected)
    nouns, truth = a['ids'].numpy(), a['truth'].numpy()
    hit = nouns == truth[:,None]
    first, second = hit[:,0], hit[:,1]
    masks = dict(rank1=first, rank2=second, ranks3_8=hit[:,2:].any(1),
                 outside_top8=(truth>=0)&~hit.any(1), name_absent=truth<0)
    accuracy = {}
    mae = 0.0
    base = a['aps']['baseline'].numpy().astype(np.float64)
    assert set(a['aps']) == set(a['swaps']) == set(report['results']) == set(conditions)
    for condition in conditions:
        swap = a['swaps'][condition].numpy()
        if condition in a['margins']:
            margin = a['margins'][condition].numpy()
            assert np.array_equal(swap, np.where(nouns[:,0]<nouns[:,1], margin<0, margin>0))
        else:
            assert (swap == (condition == 'always_swap')).all()
        ap = a['aps'][condition].numpy().astype(np.float64)
        precision = a['precisions'][condition].numpy().astype(np.float64)
        assert np.isfinite(ap).all() and ((ap>=0)&(ap<=1)).all()
        assert np.isfinite(precision).all() and ((precision>=0)&(precision<=1)).all()
        accuracy[condition] = ((~swap[first]).mean() + swap[second].mean())/2
        ref = report['results'][condition]
        assert int(swap.sum()) == ref['swaps']
        estimates = dict(mAP=ap.mean(), precision=precision.mean(), mAP_change=(ap-base).mean(),
                         balanced_name_accuracy=accuracy[condition], rank1_retention=(~swap[first]).mean(),
                         rank2_repair=swap[second].mean())
        for name, value in estimates.items():
            mae = max(mae, abs(value-ref[name]))
        for name, mask in masks.items():
            group = ref['cohorts'][name]
            assert int(mask.sum()) == group['count']
            if mask.any():
                mae = max(mae, abs((ap-base)[mask].mean()-group['AP_change']))
            else:
                assert group['AP_change'] is None
    oracle = np.maximum(base, a['aps']['always_swap'].numpy()).mean()
    mae = max(mae, abs(oracle-report['swap_oracle_map']))
    gate = all(accuracy[name] > max(0.5, accuracy['native_noun'], accuracy['noun_order'])
               and report['results'][name]['mAP_change'] > 0 for name in ('shape_verb', 'shape_adjective'))
    assert gate == report['promotion_gate']
    assert mae < 1e-7, mae
    verified[split] = dict(sample_indices_recomputed=True, decision_masks_recomputed=True,
                           numerical_aggregate_max_error=mae, gate_recomputed=True,
                           gate=gate, mean_baseline_map=float(base.mean()), swap_oracle_headroom=float(oracle-base.mean()))
print('VERIFIED', json.dumps(verified), flush=True)
(work/'validation.json').write_text(json.dumps(verified, indent=2))
files = [path for path in work.iterdir() if path.suffix in {'.py','.md','.json','.log','.pt'}]
files.extend(root.glob('*/original-worker-*.json'))
destination = root/'noun-role-contrast-v1-evidence.zip'
with zipfile.ZipFile(destination, 'x', zipfile.ZIP_DEFLATED) as output:
    for file in files:
        output.write(file, str(file.relative_to(root)))
    output.writestr('manifest.json', json.dumps({str(file.relative_to(root)): sha(file) for file in files}, indent=2))
print('ARCHIVED', destination.stat().st_size, sha(destination))

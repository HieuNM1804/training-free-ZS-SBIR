from pathlib import Path
import hashlib
import json
import zipfile

import numpy as np
import torch

root = Path('/kaggle/working/clip-rank')
work = root / 'stroke-continuity-text-v1'
launch = json.loads((work / 'launch.json').read_text())
source = json.loads((work / 'source-manifest.json').read_text())
assert launch['commit'] == source['commit']
for index, job in enumerate(launch['jobs']):
    terminal = json.loads((work / f'worker-{index}.json').read_text())
    assert terminal == {'returncode': 0, 'splits': job['splits']}, terminal
    process = Path('/proc') / str(job['pid']) / 'stat'
    assert not process.is_file() or process.read_text().split()[2] == 'Z'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

for name, checksum in source['sources'].items():
    assert sha(work / name) == checksum, name

def macro(values, labels, mask):
    return float(np.mean([values[mask & (labels == key)].mean() for key in np.unique(labels[mask])]))

sizes = {'sketchy_1': (14179, 17100, 0, 100), 'sketchy_2': (12694, 12552, 200, 200),
         'tuberlin': (2130, 27262, 0, 100)}
checked = {}
for split, size in sizes.items():
    record = json.loads((work / f'{split}.json').read_text())
    assert (record['full_query_count'], record['gallery'], record['map_k'], record['p_k']) == size
    assert record['sampled_queries'] == 1024 and not record['full_benchmark']
    assert record['reference'] == 'beta30-text-baseline-v1'
    assert record['score'] == 'text_query_cosine_with_native_rgb'
    assert all(not record[name] for name in ('training', 'gradients', 'augmentation', 'gallery_text_scores'))
    assert record['matches_baseline_every_query']
    evidence = work / f'{split}-evidence.pt'
    earlier = root / 'noun-role-contrast-v1' / evidence.name
    assert sha(evidence) == record['evidence_sha256']
    current = torch.load(evidence, map_location='cpu', weights_only=True)
    previous = torch.load(earlier, map_location='cpu', weights_only=True)
    for column in ('indices', 'labels', 'truth'):
        assert current[column].equal(previous[column]), column
    assert current['ids']['baseline'].equal(previous['ids'])
    assert current['aps']['baseline'].equal(previous['aps']['baseline'])
    assert current['precision']['baseline'].equal(previous['precisions']['baseline'])
    truth = current['truth'].numpy()
    labels = current['labels'].numpy()
    blocks = current['blocks'].numpy()
    agreed = current['density_agreement'].numpy()
    assert np.all((agreed >= 0) & (agreed <= blocks) & (blocks <= 36))
    assert int(blocks.sum()) == record['total_paired_blocks']
    assert int((blocks > 0).sum()) == record['eligible_queries']
    mixed = agreed < blocks
    eligible = blocks > 0
    ref = current['ids']['baseline'].numpy()
    matched = (ref == truth[:, None]).any(1)
    missed = (truth >= 0) & ~matched
    assert int(missed.sum()) == record['lexical_cohorts']['exact_missing_from_baseline']
    base = current['aps']['baseline'].numpy().astype(np.float64)
    base_pct = current['percentile']['baseline'].numpy()
    max_error = 0.
    for name, ap_tensor in current['aps'].items():
        ap = ap_tensor.numpy().astype(np.float64)
        precision = current['precision'][name].numpy().astype(np.float64)
        ids = current['ids'][name].numpy()
        assert np.array_equal(ids[~eligible], ref[~eligible]), name
        assert np.array_equal(ap[~eligible], base[~eligible]), name
        if name == 'fixed_support':
            assert np.array_equal(np.sort(ids,axis=-1), np.sort(ref,axis=-1))
        metric = record['results'][name]
        for expected, observed in ((ap.mean(), metric['mAP']), (precision.mean(), metric['precision']),
                                   ((ap-base).mean(), metric['delta']),
                                   ((ap-base)[eligible].mean(), metric['delta_on_eligible'])):
            max_error = max(max_error, abs(expected-observed))
        if name in current['percentile']:
            percentile = current['percentile'][name].numpy()
            seen = (ids == truth[:, None]).any(1)
            lexical = record['lexical'][name]
            assert int((missed & seen).sum()) == lexical['top8_recovered']
            assert int((matched & ~seen).sum()) == lexical['top8_newly_missing']
            max_error = max(max_error, abs(macro(percentile, labels, missed)-lexical['missing_percentile_macro']))
    assert np.array_equal(current['ids']['continuity'].numpy()[~mixed], current['ids']['density'].numpy()[~mixed])
    assert np.array_equal(current['aps']['continuity'].numpy()[~mixed], current['aps']['density'].numpy()[~mixed])
    measured_aps = record['results']
    lexical = record['lexical']
    passed = (all(measured_aps['continuity']['mAP']>measured_aps[name]['mAP']
                  for name in ('baseline','density','reversed','fixed_support'))
              and all(lexical['continuity']['missing_percentile_macro']>lexical[name]['missing_percentile_macro']
                      for name in ('baseline','density','reversed')))
    assert passed == record['gate_passed']
    assert max_error < 1e-7, max_error
    main = current['aps']['continuity'].numpy().astype(np.float64)
    dense = current['aps']['density'].numpy().astype(np.float64)
    by_condition = np.stack([v.numpy().astype(np.float64) for v in current['aps'].values()])
    current_pct = current['percentile']['continuity'].numpy()
    checked[split] = dict(error=max_error, exact_baseline=True, identical_orientation_control_exact=True,
                          diagnostic_gate=passed, queries_with_orientation_disagreement=int(mixed.sum()),
                          continuity_minus_density_AP_on_disagreement=float((main-dense)[mixed].mean()),
                          conditional_word_percentile_change=macro(current_pct-base_pct,labels,missed),
                          two_ranking_oracle_headroom=float((np.maximum(base,main)-base).mean()),
                          all_fixed_rankings_oracle_headroom=float((by_condition.max(0)-base).mean()))
(work / 'validation.json').write_text(json.dumps(checked, indent=2))
print('VERIFIED', json.dumps(checked), flush=True)
files = [p for p in work.iterdir() if p.suffix in {'.py','.md','.json','.log','.pt'}]
destination = root / 'stroke-continuity-text-v1-evidence.zip'
with zipfile.ZipFile(destination,'x',zipfile.ZIP_DEFLATED) as archive:
    for path in files:
        archive.write(path,str(path.relative_to(root)))
    archive.writestr('manifest.json',json.dumps({str(path.relative_to(root)):sha(path) for path in files},indent=2))
print('ARCHIVED',destination.stat().st_size,sha(destination))

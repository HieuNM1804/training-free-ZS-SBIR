"""Verify the archived per-query scores and package one complete three-split Kaggle run."""
from pathlib import Path
import hashlib
import json
import zipfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SPLITS = ('sketchy_1', 'sketchy_2', 'tuberlin')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(split, anchor):
    report = json.loads((HERE / f'{split}.json').read_text())
    evidence = HERE / f'{split}-evidence.pt'
    assert sha(evidence) == report['evidence_sha256']
    data = torch.load(evidence, weights_only=True, map_location='cpu')
    assert report['queries'] == anchor['queries'] and report['gallery'] == anchor['gallery']
    assert report['coverage'] == anchor['coverage'] and report['protocol'] == anchor['protocol']
    assert (report['map_k'], report['p_k']) == (anchor['map_k'], anchor['p_k'])
    n = anchor['queries']
    ap = {k: v.double().numpy() for k, v in data['aps'].items()}
    pr = {k: v.double().numpy() for k, v in data['precisions'].items()}
    assert set(ap) == set(pr) == set(report['outcomes'])
    for name in ap:
        assert ap[name].shape == pr[name].shape == (n,)
        assert np.isfinite(ap[name]).all() and ((0 <= ap[name]) & (ap[name] <= 1.000001)).all()
        assert np.isfinite(pr[name]).all() and ((0 <= pr[name]) & (pr[name] <= 1)).all()
        assert abs(report['outcomes'][name]['mAP'] - ap[name].mean()) < 2e-7
        assert abs(report['outcomes'][name]['precision'] - pr[name].mean()) < 2e-7
    assert abs(ap['baseline'].mean() - anchor['mAP']) < 1e-6
    assert abs(pr['baseline'].mean() - anchor['precision']) < 1e-6
    for name, row in report['comparisons'].items():
        assert abs((ap['bound'] - ap[name]).mean() - row['change']) < 2e-12
    oracle = np.maximum.reduce([ap[k] for k in ('bound', 'reversed', 'baseline')])
    assert abs((oracle - ap['baseline']).mean() - report['finite_choice_oracle_gain']) < 2e-12
    margins = data['pairs']['margin'].numpy()
    slopes = data['pairs']['slope'].numpy()
    assert report['hard_pairs']['baseline_errors'] == (margins < 0).sum()
    assert report['hard_pairs']['unrepairable_at_any_nonnegative_scale'] == ((margins < 0) & (slopes <= 0)).sum()
    assert report['hard_pairs']['repairable_at_natural_scale'] == ((margins < 0) & (margins + slopes > 0)).sum()
    cue, ids, labels = data['cue'].numpy(), data['ids'].numpy(), data['labels'].numpy()
    grouped = np.stack([labels, ids[:, 0]], axis=1)
    _, inv, count = np.unique(grouped, axis=0, return_inverse=True, return_counts=True)
    use = count[inv] > 1
    def centered(values):
        return (values - (np.bincount(inv, weights=values) / count)[inv])[use]
    for name in ('baseline_readout', 'sketch_readout'):
        cov = np.corrcoef(centered(cue), centered(data[name].numpy()))[0, 1]
        expected = report['readout']['within_class_and_noun_correlation'][name]
        if np.isfinite(cov):
            assert abs(cov - expected) < 1e-11
        else:
            assert expected is None
    return dict(queries=n, gallery=anchor['gallery'], mAP=float(ap['bound'].mean()),
                precision=float(pr['bound'].mean()), baseline_mAP=float(ap['baseline'].mean()),
                delta_mAP=float((ap['bound'] - ap['baseline']).mean()), matched_sign_delta=float((ap['bound'] - ap['reversed']).mean()),
                full_query_coverage=True, official_protocol=True, evidence_sha256=sha(evidence))


def main():
    launch = json.loads((HERE / 'launch.json').read_text())
    for worker in launch['jobs']:
        status = json.loads((HERE / f'worker-{worker["gpu"]}.json').read_text())
        assert status['exit_code'] == 0
    anchors = {r['split']: r for r in json.loads((HERE / 'baseline-summary.json').read_text())['results']}
    result = {s: verify(s, anchors[s]) for s in SPLITS}
    validation = HERE / 'validation.json'
    validation.write_text(json.dumps(result, indent=2))
    names = ['evaluate.py', 'shape_query.py', 'verify_results.py', 'protocol.md', 'baseline-summary.json',
             'source-manifest.json', 'launch.json', 'validation.json']
    for job in launch['jobs']:
        names += [f'worker-{job["gpu"]}.json', f'gpu-{job["gpu"]}.log']
    for s in SPLITS:
        names += [f'{s}.json', f'{s}-evidence.pt']
    manifest = {n: sha(HERE / n) for n in names}
    temporary = HERE / 'evidence.partial'
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for name in names:
            z.write(HERE / name, name)
        z.writestr('manifest.json', json.dumps(manifest, indent=2))
    destination = HERE / 'evidence.zip'
    temporary.replace(destination)
    print(json.dumps({'sha256': sha(destination), 'bytes': destination.stat().st_size, 'results': result}))


if __name__ == '__main__':
    main()

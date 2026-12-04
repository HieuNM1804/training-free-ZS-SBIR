"""Full KD-SBIR evaluation of a frozen sketch-conditioned CLIP text query."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch
from torch.nn.functional import normalize

HERE = Path(__file__).resolve().parent
ROOT = Path('/kaggle/working/clip-rank')
sys.path.insert(0, str(ROOT / 'noun-role-contrast-v1'))

import reference_query as reference
from caption_encoder import CaptionEncoder, digest
from competition import sketch_logits
from diagnostics import per_query_metrics
from run import exact_names, load_assets

from shape_query import binding_queries, descriptor_differences, effective_atoms, ink_anisotropy

SPLITS = ('sketchy_1', 'sketchy_2', 'tuberlin')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, value):
    target = path.with_suffix('.tmp')
    target.write_text(json.dumps(value, indent=2, allow_nan=False))
    target.replace(path)


def sketch_paths(split, expected):
    group = 'tuberlin' if split == 'tuberlin' else 'sketchy'
    classes = set(json.loads((ROOT / 'sketchy/classes.json').read_text())[split])
    paths = []
    for part in range(4):
        names, _, extra = torch.load(ROOT / group / f'tu-sketch-{part}.pt',
                                    weights_only=True, map_location='cpu')
        assert extra is None
        paths.extend(p for p in names if Path(p).parent.name in classes)
    assert len(set(paths)) == len(paths) == expected['count']
    assert hashlib.sha256('\n'.join(paths).encode()).hexdigest() == expected['path_sha256']
    return paths


def make_queries(base, sketches, cue, photo_dirs, generic, sketch_dirs):
    atoms = effective_atoms(base)
    chunks, extra = {}, {}
    errors = {}
    for start in range(0, len(sketches), 96):
        part = slice(start, start + 96)
        raw = sketches[part]
        values, ids = sketch_logits(base, raw).topk(8, dim=-1)
        vectors, displacement, angles, checks = binding_queries(
            atoms, ids, values.softmax(-1), cue[part], photo_dirs, generic)
        official = reference.query(base, raw, k=8, beta=30.0)
        checks['baseline_replay'] = float((official - vectors['baseline'].float()).abs().max())
        assert checks['baseline_replay'] < 1e-7
        diagnostics = {
            'ids': ids.cpu(), 'delta': displacement, 'exact_origin': vectors['baseline'], 'angles': angles.cpu(),
            'sketch_readout': (normalize(raw.double(), dim=-1) * sketch_dirs[ids[:, 0]]).sum(-1).cpu(),
            'baseline_readout': (normalize(official.double(), dim=-1) * photo_dirs[ids[:, 0]]).sum(-1).cpu(),
        }
        vectors['baseline'] = official
        for name, query in vectors.items():
            chunks.setdefault(name, []).append(query.float())
        for name, value in diagnostics.items():
            extra.setdefault(name, []).append(value)
        for name, value in checks.items():
            errors[name] = max(errors.get(name, 0.), value)
    return ({name: torch.cat(values) for name, values in chunks.items()},
            {name: torch.cat(values) for name, values in extra.items()}, errors)


def hardest_pairs(baseline, direction, photos, query_labels, photo_labels):
    unit_photos = normalize(photos.double(), dim=-1)
    positive, negative, margins, slopes = [], [], [], []
    for start in range(0, len(baseline), 32):
        interval = slice(start, start + 32)
        query = normalize(baseline[interval].double(), dim=-1)
        scores = query @ unit_photos.T
        relevant = (query_labels[interval, None] == photo_labels[None]).to(scores.device)
        pos = scores.masked_fill(~relevant, -torch.inf).argmax(1)
        neg = scores.masked_fill(relevant, -torch.inf).argmax(1)
        diff = unit_photos[pos] - unit_photos[neg]
        positive.append(pos.cpu())
        negative.append(neg.cpu())
        margins.append((query * diff).sum(1).cpu())
        slopes.append((direction[interval] * diff).sum(1).cpu())
    return {name: torch.cat(rows) for name, rows in (
        ('positive', positive), ('negative', negative), ('margin', margins), ('slope', slopes))}


def summarize_readouts(cue, classes, ids, readouts):
    _, groups = torch.stack((classes, ids[:, 0]), dim=1).unique(dim=0, return_inverse=True)
    counts = groups.bincount()
    use = counts[groups] > 1

    def residual(x):
        means = torch.zeros(len(counts), dtype=x.dtype).scatter_add_(0, groups, x) / counts
        return (x - means[groups])[use]

    x = residual(cue)
    estimates = {}
    for name, values in readouts.items():
        y = residual(values)
        norm = x.norm() * y.norm()
        estimates[name] = float((x @ y) / norm) if norm > 0 else None
    return {'queries_in_repeated_groups': int(use.sum()), 'repeated_groups': int((counts > 1).sum()),
            'within_class_and_noun_correlation': estimates}


def paired_change(a, b, labels):
    difference = (a.double() - b.double()).numpy()
    code = labels.numpy()
    by_class = np.bincount(code, weights=difference)
    count = np.bincount(code)
    assert np.all(count > 0)
    draws = np.random.default_rng(42).integers(0, len(count), size=(5000, len(count)))
    means = by_class[draws].sum(1) / count[draws].sum(1)
    return {'change': float(difference.mean()), 'macro_change': float((by_class / count).mean()),
            'class_bootstrap_95pct': np.quantile(means, [.025, .975]).tolist()}


def summary(aps, precision, labels, truth, extra, cue, pairs):
    delta_ap = aps['bound'] - aps['baseline']
    missing = truth < 0
    matches = truth == extra['ids'][:, 0]
    cohorts = {'correct_first_noun': matches, 'first_noun_incorrect_but_name_available': ~missing & ~matches,
               'name_outside_catalog': missing}
    summary_cohorts = {name: {'queries': int(mask.sum()),
                               'mean_AP_change': float(delta_ap[mask].mean()) if mask.any() else None}
                       for name, mask in cohorts.items()}
    outcomes = {name: {'mAP': float(ap.mean()), 'precision': float(precision[name].mean()),
                        'vs_baseline': paired_change(ap, aps['baseline'], labels)} for name, ap in aps.items()}
    comparisons = {name: paired_change(aps['bound'], aps[name], labels)
                   for name in ('baseline', 'reversed', 'generic')}
    failed = pairs['margin'] < 0
    unrepairable = failed & (pairs['slope'] <= 0)
    finite_oracle = torch.stack([aps[k] for k in ('baseline', 'bound', 'reversed')]).amax(0)
    sign_delta = aps['bound'] - aps['reversed']
    return {
        'outcomes': outcomes, 'comparisons': comparisons, 'cohorts': summary_cohorts,
        'finite_choice_oracle_gain': float((finite_oracle.double() - aps['baseline'].double()).mean()),
        'sign_wins_losses_ties': [int((sign_delta > 0).sum()), int((sign_delta < 0).sum()), int((sign_delta == 0).sum())],
        'hard_pairs': {'baseline_errors': int(failed.sum()), 'unrepairable_at_any_nonnegative_scale': int(unrepairable.sum()),
                       'repairable_at_natural_scale': int((failed & (pairs['margin'] + pairs['slope'] > 0)).sum())},
        'readout': summarize_readouts(cue, labels, extra['ids'], {k: extra[k] for k in ('sketch_readout', 'baseline_readout')}),
        'shape': {'wide': int((cue > 0).sum()), 'tall': int((cue < 0).sum()), 'neutral': int((cue == 0).sum()),
                  'mean_absolute_anisotropy': float(cue.abs().mean()), 'mean_unit_query_displacement': float(extra['angles'].mean())},
    }


@torch.inference_mode()
def evaluate(split, base, words, photo_dirs, generic, sketch_dirs, checkpoint, official):
    archived = {v['split']: v for v in json.loads((HERE / 'baseline-summary.json').read_text())['results']}[split]
    sketches, gallery, labels, photo_labels, coverage = reference.load_split(split)
    assert archived['coverage'] == coverage and archived['protocol'] == official
    paths = sketch_paths(split, coverage['sketch'])
    with ThreadPoolExecutor(max_workers=3) as readers:
        cue = torch.tensor(list(readers.map(ink_anisotropy, paths)), dtype=torch.float64)
    assert cue.isfinite().all() and cue.abs().max() <= 1
    vectors, extra, checks = make_queries(base, sketches, cue.cuda(), photo_dirs, generic, sketch_dirs)
    assert all(v.shape == sketches.shape for v in vectors.values())
    # All queries are frozen before labels, gallery embeddings or class-to-noun mappings enter any diagnostic.
    truth = exact_names(split, labels, words)
    pairs = hardest_pairs(extra.pop('exact_origin'), extra.pop('delta'), gallery, labels, photo_labels)
    assert torch.equal(photo_labels[pairs['positive']], labels) and torch.all(photo_labels[pairs['negative']] != labels)
    measure = per_query_metrics()
    aps, precisions = {}, {}
    for name in ('baseline', *(n for n in vectors if n != 'baseline')):
        aps[name], precisions[name], map_k, p_k = measure(vectors[name], gallery, labels, photo_labels, split)
        assert (map_k, p_k) == (archived['map_k'], archived['p_k'])
        if name == 'baseline':
            checks['archived_full_mAP'] = abs(float(aps[name].mean()) - archived['mAP'])
            checks['archived_full_precision'] = abs(float(precisions[name].mean()) - archived['precision'])
            assert max(checks.values()) < 1e-6, checks
        print('EVALUATED', split, name, float(aps[name].mean()), flush=True)
    for name in ('baseline', 'bound'):
        check = reference._retrieval_metrics(vectors[name][:13], gallery, labels[:13], photo_labels, split)
        assert check[0] == aps[name][:13].mean() and check[1] == precisions[name][:13].mean()
    measurements = summary(aps, precisions, labels, truth, extra, cue, pairs)
    evidence = HERE / f'{split}-evidence.pt'
    temp = evidence.with_suffix('.part')
    torch.save(dict(labels=labels, truth=truth, cue=cue, pairs=pairs, **extra, aps=aps, precisions=precisions), temp)
    os.replace(temp, evidence)
    report = dict(split=split, queries=len(sketches), gallery=len(gallery), coverage=coverage,
                  full_benchmark=True, score='single_text_embedding_cosine_native_RGB',
                  reference='beta30-text-baseline-v1', training=False, gradient=False, augmentation=False,
                  inductive_inference=True, configuration_chosen_on_unseen=False, previously_inspected_splits=True,
                  protocol=official, checkpoint_sha256=checkpoint, map_k=map_k, p_k=p_k, checks=checks,
                  evidence_sha256=sha(evidence), **measurements)
    atomic_json(HERE / f'{split}.json', report)
    print('COMPLETE', split, flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('splits', nargs='+', choices=SPLITS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    official = reference.protocol()
    base, words, _, model, fingerprint = load_assets()
    encoder = CaptionEncoder(model)
    photo_dirs, generic = descriptor_differences(encoder, words, 'photo')
    sketch_dirs, _ = descriptor_differences(encoder, words, 'sketch')
    for split in args.splits:
        assert not (HERE / f'{split}.json').exists(), split
        evaluate(split, base, words, photo_dirs, generic, sketch_dirs, fingerprint, official)
    assert digest(model) == fingerprint and all(not p.requires_grad and p.grad is None for p in model.parameters())


if __name__ == '__main__':
    main()

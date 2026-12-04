"""Test a prompt-domain direction while preserving contrasts among the selected nouns."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

import torch
from torch.nn.functional import normalize


OUTPUT = Path(__file__).resolve().parent
ROOT = Path('/kaggle/working/clip-rank')
PRIOR = ROOT / 'noun-role-contrast-v1'
sys.path.insert(0, str(PRIOR))

import reference_query as reference
from competition import sketch_logits
from diagnostics import per_query_metrics
from run import exact_names, load_assets, text_query


SPLITS = ('sketchy_1', 'sketchy_2', 'tuberlin')
CONTROLS = ('unprotected', 'public_axis', 'equal_angle')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def transform(base, row):
    return normalize(((row @ base.output_basis) * base.output_scale) @ base.output_basis.T, dim=-1)


def complement(vector, basis):
    if vector.ndim == 2:
        vector = vector[:, None]
        return (vector - (vector @ basis.mT) @ basis).squeeze(1)
    return vector - (vector @ basis.mT) @ basis


def remove(vector, direction):
    return vector - (vector * direction).sum(-1, keepdim=True) * direction


def equal_angle_axis(query, measured, basis):
    residual = complement(query, basis)
    radius = residual.norm(dim=-1, keepdim=True)
    parallel = normalize(residual, dim=-1)
    pivot = complement(measured.roll(1, dims=-1), basis)
    tangent = normalize(remove(pivot, parallel), dim=-1)
    coefficient = (query * measured).sum(-1, keepdim=True)
    fraction = torch.where(radius > 1e-12, coefficient / radius.clamp_min(1e-12), 0.).clamp(-1, 1)
    return fraction * parallel + (1 - fraction.square()).clamp_min(0).sqrt() * tangent


def projected_queries(query, src, tgt, global_shift):
    within = torch.cat((src[:, 1:] - src[:, :1], tgt[:, 1:] - tgt[:, :1]), dim=1)
    _, singular, basis = torch.linalg.svd(within, full_matrices=False)
    tolerance = within.shape[-1] * torch.finfo(within.dtype).eps
    basis = basis * (singular > tolerance * singular[:, :1])[:, :, None]
    raw_shift = tgt - src
    protected = complement(raw_shift, basis)
    common_error = float((protected[:, 1:] - protected[:, :1]).abs().max())
    primary_axis = normalize(protected[:, 0], dim=-1)
    axes = {
        'protected': primary_axis,
        'unprotected': normalize(raw_shift.mean(1), dim=-1),
        'public_axis': normalize(complement(global_shift.expand_as(query), basis), dim=-1),
        'equal_angle': equal_angle_axis(query, primary_axis, basis),
    }
    unnormalized = {name: remove(query, axis) for name, axis in axes.items()}
    lexical_error = max(float(((unnormalized[name] - query)[:, None] @ within.mT).abs().max())
                        for name in ('protected', 'public_axis', 'equal_angle'))
    result = {name: normalize(z, dim=-1) for name, z in unnormalized.items()}
    displacement = {name: (z - query).norm(dim=-1) for name, z in result.items()}
    angle_error = float((displacement['protected'] - displacement['equal_angle']).abs().max())
    checks = dict(common_shift_error=common_error, protected_contrast_error=lexical_error,
                  same_angle_error=angle_error)
    assert max(checks.values()) < 3e-10, checks
    return {name: z.float() for name, z in result.items()}, checks, displacement


def hard_pairs(query, gallery, labels, target):
    visual = normalize(gallery.double(), dim=-1)
    idx = []
    for start in range(0, len(query), 32):
        end = start + 32
        scores = normalize(query[start:end].double(), dim=-1) @ visual.T
        relevant = (labels[start:end, None] == target[None]).to(scores.device)
        above = scores.masked_fill(~relevant, -torch.inf).argmax(-1)
        below = scores.masked_fill(relevant, -torch.inf).argmax(-1)
        idx.append(torch.stack((above, below), dim=-1).cpu())
    pairs = torch.cat(idx)
    assert target[pairs[:, 0]].equal(labels) and (target[pairs[:, 1]] != labels).all()
    return pairs, visual[pairs[:, 0]] - visual[pairs[:, 1]]


def margins_by_condition(vectors, pair_differences, state):
    result, margins = {}, {}
    for name, q in vectors.items():
        margins[name] = (normalize(q.double(), dim=-1) * pair_differences).sum(-1).cpu()
    reference_margin = margins['baseline']
    for name, margin in margins.items():
        delta = margin - reference_margin
        repairs = (reference_margin < 0) & (margin > 0)
        harms = (reference_margin > 0) & (margin < 0)
        result[name] = {key: dict(count=int(mask.sum()), repairs=int((repairs & mask).sum()),
                                  harms=int((harms & mask).sum()),
                                  mean_margin_change=float(delta[mask].mean()) if mask.any() else None)
                        for key, mask in state.items()}
    return result, margins


@torch.inference_mode()
def run(split, base, words, source, target, global_shift, fingerprint, official):
    started = time.monotonic()
    all_sketch, gallery, labels, photo_labels, coverage = reference.load_split(split)
    prior_report = json.loads((PRIOR / f'{split}.json').read_text())
    prior_path = PRIOR / f'{split}-evidence.pt'
    assert sha(prior_path) == prior_report['evidence_sha256']
    prior = torch.load(prior_path, weights_only=True, map_location='cpu')
    assert coverage == prior_report['coverage'] and official == prior_report['protocol']
    idx = prior['indices']
    sample = all_sketch[idx]
    values, ids = sketch_logits(base, sample).topk(8, dim=-1)
    weights = values.softmax(-1)
    baseline = reference.query(base, sample, k=8, beta=30.0)
    replay = float((text_query(base, ids, weights) - baseline).abs().max())
    assert replay < 1e-7 and ids.cpu().equal(prior['ids'])
    gathered, angles, checks = {}, {}, dict(baseline_text_query=replay)
    for batch in range(0, len(sample), 128):
        interval = slice(batch, batch + 128)
        selected = ids[interval]
        amended, stats, motions = projected_queries(normalize(baseline[interval].double(), dim=-1),
                                                    source[selected], target[selected], global_shift)
        for name, query in amended.items():
            gathered.setdefault(name, []).append(query)
            angles.setdefault(name, []).append(motions[name].cpu())
        for name, error in stats.items():
            checks[name] = max(checks.get(name, 0.), error)
    vectors = {'baseline': baseline, **{name: torch.cat(parts) for name, parts in gathered.items()}}
    angles = {name: torch.cat(parts) for name, parts in angles.items()}
    assert all(x.isfinite().all() for x in vectors.values())
    # The same evaluator and fixed diagnostic pairs use labels after all queries exist.
    labels = labels[idx]
    names = exact_names(split, labels, words)
    assert labels.equal(prior['labels']) and names.equal(prior['truth'])
    ids = ids.cpu()
    paired, differences = hard_pairs(baseline, gallery, labels, photo_labels)
    included = (names[:, None] == ids).any(1)
    cohorts = dict(all=torch.ones_like(included), included=included,
                   omitted=(names >= 0) & ~included, absent=names < 0)
    pair_results, margins = margins_by_condition(vectors, differences, cohorts)
    measure = per_query_metrics()
    results, aps, precision = {}, {}, {}
    for name, q in vectors.items():
        aps[name], precision[name], map_k, p_k = measure(q, gallery, labels, photo_labels, split)
        results[name] = dict(mAP=float(aps[name].mean()), precision=float(precision[name].mean()),
                             delta=float((aps[name] - aps['baseline']).mean()))
        print('EVALUATED', split, name, results[name]['mAP'], flush=True)
    assert aps['baseline'].equal(prior['aps']['baseline'])
    assert precision['baseline'].equal(prior['precisions']['baseline'])
    included_pairs = pair_results['protected']['included']
    gain = all(results['protected']['mAP'] > results[name]['mAP'] for name in ('baseline', *CONTROLS))
    gate = gain and included_pairs['repairs'] > included_pairs['harms']
    evidence = OUTPUT / f'{split}-evidence.pt'
    torch.save(dict(aps=aps, precision=precision, margins=margins, pairs=paired, indexes=idx,
                    labels=labels, words=ids, exact=names, displacement=angles), evidence)
    record = dict(split=split, queries=len(sample), total_queries=len(all_sketch), gallery=len(gallery),
                  coverage=coverage, protocol=official, map_k=map_k, p_k=p_k,
                  checkpoint_sha256=fingerprint, evidence_sha256=sha(evidence), full_benchmark=False,
                  exact_baseline=True, score='text_query_cosine_with_native_rgb',
                  training=False, gradients=False, augmentation=False, gallery_text_scores=False,
                  checks=checks, results=results, fixed_pairs=pair_results, gate_passed=gate,
                  mean_query_displacement={name: float(value.mean()) for name, value in angles.items()},
                  seconds=time.monotonic() - started)
    (OUTPUT / f'{split}.json').write_text(json.dumps(record, indent=2))
    print('COMPLETE', split, 'gate', gate, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('splits', nargs='+', choices=SPLITS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    official = reference.protocol()
    base, words, nouns, clip, fingerprint = load_assets()
    del clip
    source = transform(base, nouns)
    target = transform(base, base.target)
    global_shift = (target - source).mean(0)
    for split in args.splits:
        assert not (OUTPUT / f'{split}.json').exists()
        run(split, base, words, source, target, global_shift, fingerprint, official)


if __name__ == '__main__':
    main()

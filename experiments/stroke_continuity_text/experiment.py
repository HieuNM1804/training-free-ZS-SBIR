"""Use physical stroke continuity to select a single text query for RGB retrieval."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

import torch
from torch.utils.data import DataLoader


OUTPUT = Path(__file__).resolve().parent
ROOT = Path('/kaggle/working/clip-rank')
PRIOR = ROOT / 'noun-role-contrast-v1'
sys.path.insert(0, str(PRIOR))

from run import exact_names, load_assets, text_query
from caption_encoder import digest
from competition import sketch_logits
from diagnostics import per_query_metrics
import reference_query as reference

from stroke_pairing import likelihoods, orientations, verify
from image_data import Images
from trace_reader import Contribution, luminance, official_paths


SPLITS = ('sketchy_1', 'sketchy_2', 'tuberlin')
CONTROLS = ('continuity', 'density', 'reversed')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_local(paths, global_features, base, clip):
    loader = DataLoader(Images(paths), batch_size=48, shuffle=False, num_workers=2, pin_memory=True)
    captured = {name: [] for name in CONTROLS}
    row_counts, density_agreement = [], []
    reader = Contribution(clip)
    offset = 0
    checks = dict(native_feature=0., native_attention=0., opposite_likelihood=0.)
    try:
        for batch in loader:
            images = batch.cuda(non_blocking=True)
            native, _, patch, _, error = reader.read(images)
            end = offset + len(images)
            checks['native_feature'] = max(checks['native_feature'],
                                           float((native - global_features[offset:end]).abs().max()))
            checks['native_attention'] = max(checks['native_attention'], error)
            # Recover an exact zero ink value for white after reversing CLIP image normalization.
            ink = 1 - (255 * luminance(images)).round() / 255
            connection, density = orientations(ink)
            profile = sketch_logits(base, patch).softmax(-1).reshape(len(images), 7, 7, 601)
            relative = likelihoods(profile, connection, density)
            error = (relative['continuity'] + relative['reversed'] - 1).abs().max()
            checks['opposite_likelihood'] = max(checks['opposite_likelihood'], float(error))
            for name, values in relative.items():
                captured[name].append((2 * values).log())
            row_counts.append((connection != 0).sum((1, 2)).cpu())
            density_agreement.append(((connection.sign() == density) & (connection != 0)).sum((1, 2)).cpu())
            offset = end
    finally:
        reader.close()
    assert offset == len(paths) and max(checks.values()) < 1e-5, checks
    assert checks['opposite_likelihood'] < 2e-12
    return {k: torch.cat(v) for k, v in captured.items()}, torch.cat(row_counts), torch.cat(density_agreement), checks


def selections(base, sketch, evidence, row_counts):
    logits = sketch_logits(base, sketch)
    values, ids = logits.topk(8, dim=-1)
    weights = values.softmax(-1)
    baseline = reference.query(base, sketch, k=8, beta=30.0)
    replay = float((text_query(base, ids, weights) - baseline).abs().max())
    assert replay < 1e-7, replay
    adjusted = {name: logits + correction for name, correction in evidence.items()}
    orders = {'baseline': ids}
    orders.update({name: score.topk(8, dim=-1).indices for name, score in adjusted.items()})
    order = adjusted['continuity'].gather(1, ids).argsort(dim=-1, descending=True, stable=True)
    orders['fixed_support'] = ids.gather(1, order)
    valid = (row_counts > 0).to(ids.device)
    orders = {name: torch.where(valid[:, None], order, ids) for name, order in orders.items()}
    assert orders['fixed_support'].sort(-1).values.equal(ids.sort(-1).values)
    variant = {name: text_query(base, selected, weights) for name, selected in orders.items() if name != 'baseline'}
    variant['baseline'] = baseline
    if (~valid).any():
        assert all(float((x[~valid] - baseline[~valid]).abs().max()) < 1e-7 for x in variant.values())
    return orders, variant, dict(baseline_query_replay_error=replay), {'baseline': logits, **adjusted}


def summarize(aps, precision, ids, logits, truth, classes, blocks):
    results, ranks, lexical = {}, {}, {}
    covered = truth >= 0
    has_name = {name: (chosen == truth[:, None]).any(1) for name, chosen in ids.items()}
    missing = covered & ~has_name['baseline']
    seen_classes = classes[missing].unique()
    for name, scores in logits.items():
        gold = scores.gather(1, truth.clamp_min(0)[:, None])
        percentile = ((scores < gold).sum(1) + ((scores == gold).sum(1) - 1) / 2).double() / 600
        ranks[name] = percentile
        macro = torch.stack([percentile[missing & (classes == c)].mean() for c in seen_classes]).mean()
        lexical[name] = dict(missing_percentile_macro=float(macro), top8_recovered=int((missing & has_name[name]).sum()),
                             top8_newly_missing=int((has_name['baseline'] & ~has_name[name]).sum()))
    for name, ap in aps.items():
        delta = ap - aps['baseline']
        eligible = delta[blocks > 0]
        results[name] = dict(mAP=float(ap.mean()), precision=float(precision[name].mean()), delta=float(delta.mean()),
                             delta_on_eligible=float(eligible.mean()) if len(eligible) else None)
    return results, lexical, ranks, dict(covered=int(covered.sum()), exact_missing_from_baseline=int(missing.sum()),
                                         missing_classes=len(seen_classes))


@torch.inference_mode()
def run(split, base, words, clip, checkpoint_sha, official):
    started = time.monotonic()
    q, gallery, labels, gallery_labels, coverage = reference.load_split(split)
    previous = torch.load(PRIOR / f'{split}-evidence.pt', map_location='cpu', weights_only=True)
    previous_report = json.loads((PRIOR / f'{split}.json').read_text())
    assert sha(PRIOR / f'{split}-evidence.pt') == previous_report['evidence_sha256']
    assert coverage == previous_report['coverage'] and official == previous_report['protocol']
    indices = previous['indices']
    assert len(indices.unique()) == len(indices) == 1024
    paths = official_paths(split, coverage)['sketch']
    raw = q[indices]
    local, blocks, density_agreement, checks = read_local([paths[i] for i in indices], raw, base, clip)
    selected, vectors, invariants, logits = selections(base, raw, local, blocks)
    checks.update(invariants)
    # Apply benchmark labels only to fixed retrieval vectors and lexical summaries.
    labels = labels[indices]
    truth = exact_names(split, labels, words)
    assert labels.equal(previous['labels']) and truth.equal(previous['truth'])
    metrics = per_query_metrics()
    aps, precision = {}, {}
    for name, query in vectors.items():
        aps[name], precision[name], map_k, p_k = metrics(query, gallery, labels, gallery_labels, split)
        print('EVALUATED', split, name, float(aps[name].mean()), flush=True)
    assert aps['baseline'].equal(previous['aps']['baseline']) and precision['baseline'].equal(previous['precisions']['baseline'])
    results, lexical, ranks, cohorts = summarize(
        aps, precision, {name: ids.cpu() for name, ids in selected.items()},
        {name: scores.cpu() for name, scores in logits.items()}, truth, labels, blocks)
    for condition in ('baseline', 'density', 'reversed'):
        assert condition in lexical
    mAP_pass = all(results['continuity']['mAP'] > results[name]['mAP']
                   for name in ('baseline', 'density', 'reversed', 'fixed_support'))
    lexical_pass = all(lexical['continuity']['missing_percentile_macro'] > lexical[name]['missing_percentile_macro']
                       for name in ('baseline', 'density', 'reversed'))
    path = OUTPUT / f'{split}-evidence.pt'
    torch.save(dict(indices=indices, labels=labels, truth=truth, blocks=blocks, density_agreement=density_agreement,
                    ids={k: v.cpu() for k, v in selected.items()}, aps=aps, precision=precision, percentile=ranks), path)
    summary = dict(split=split, sampled_queries=len(indices), full_query_count=len(q), gallery=len(gallery),
                   full_benchmark=False, map_k=map_k, p_k=p_k, coverage=coverage, protocol=official,
                   checkpoint_sha256=checkpoint_sha, evidence_sha256=sha(path), matches_baseline_every_query=True,
                   training=False, gradients=False, augmentation=False, gallery_text_scores=False,
                   reference='beta30-text-baseline-v1', score='text_query_cosine_with_native_rgb',
                   checks=checks, eligible_queries=int((blocks > 0).sum()),
                   total_paired_blocks=int(blocks.sum()), density_agreement_count=int(density_agreement.sum()),
                   results=results, lexical=lexical, lexical_cohorts=cohorts, gate_passed=mAP_pass and lexical_pass,
                   seconds=time.monotonic() - started)
    (OUTPUT / f'{split}.json').write_text(json.dumps(summary, indent=2))
    print('COMPLETE', split, 'geometry', summary['eligible_queries'], 'gate', summary['gate_passed'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('splits', nargs='+', choices=SPLITS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    verify('cuda')
    official = reference.protocol()
    base, words, _, clip, checkpoint_sha = load_assets()
    for split in args.splits:
        assert not (OUTPUT / f'{split}.json').exists()
        run(split, base, words, clip, checkpoint_sha, official)
    assert digest(clip) == checkpoint_sha and all(p.grad is None and not p.requires_grad for p in clip.parameters())


if __name__ == '__main__':
    main()

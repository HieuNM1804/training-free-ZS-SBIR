"""Diagnose monotone-fusion limits on the archived conditional retrieval pairs."""
from pathlib import Path
import hashlib
import io
import json
import zipfile

import torch


P = Path('/kaggle/working/clip-rank')
OUT = P / 'visual-factor-feasibility-v1'
SPLITS = ('sketchy_1', 'sketchy_2', 'tuberlin')


def archive(root):
    evidence = root / 'evidence.zip'
    manifest = json.loads((root / 'manifest.json').read_text())
    assert hashlib.sha256(evidence.read_bytes()).hexdigest() == manifest['archive_sha256']
    return zipfile.ZipFile(evidence), manifest['archive_sha256']


def data(bundle, split):
    return torch.load(io.BytesIO(bundle.read(f'{split}-evidence.pt')), weights_only=True, map_location='cpu')


def macro_weights(labels):
    _, row, counts = labels.unique(return_inverse=True, return_counts=True)
    return counts[row].double().reciprocal() / len(counts)


def exact_scale_ceiling(text, visual, weights):
    """At most one reversal per pair, ordered by its unique positive breakpoint."""
    original = float(weights[text > 0].sum())
    after_zero = (text > 0) | ((text == 0) & (visual > 0))
    initial = weights[after_zero].sum()
    candidate = (text * visual) < 0
    breaks = -text[candidate] / visual[candidate]
    order = breaks.argsort(stable=True)
    updates = (weights[candidate] * visual[candidate].sign())[order]
    boundaries, counts = breaks[order].unique_consecutive(return_counts=True)
    interval_scores = torch.cat((initial[None], initial + updates.cumsum(0)[counts.cumsum(0) - 1]))
    best = max(original, float(interval_scores.max()))
    assert 0 <= best <= 1 + 1e-12
    # Confirm direct evaluation at fixed, distributed intervals of the analytical partition.
    probes = torch.linspace(0, len(boundaries), min(len(boundaries)+1, 19)).long()
    error = 0.
    new_win = (text <= 0) & (visual > 0)
    loses = (text > 0) & (visual < 0)
    for i in probes.tolist():
        lower = float(boundaries[i-1]) if i else 0.
        upper = float(boundaries[i]) if i < len(boundaries) else max(1., lower * 2)
        scale = lower / 2 + upper / 2
        direct = float(weights[(text + scale * visual) > 0].sum())
        error = max(error, abs(direct - float(interval_scores[i])))
    assert error < 1e-11, error
    crossing = -text[new_win] / visual[new_win]
    quantiles = (.25, .5, .75)
    return dict(original=original, single_scale_ceiling=best, single_scale_headroom=best - original,
                any_per_pair_scale_ceiling=float(weights[(text > 0) | new_win].sum()),
                recoverable_when_scaled=int(new_win.sum()), correct_at_risk=int(loses.sum()),
                scale_one_repair=int(((text <= 0) & ((text + visual) > 0)).sum()),
                scale_one_harm=int(((text > 0) & ((text + visual) <= 0)).sum()),
                required_scale_quantiles=([float(x) for x in crossing.quantile(torch.tensor(quantiles, dtype=torch.double))]
                                          if len(crossing) else []), direct_replay_error=error)


def summarize(text_pairs, coarse_pairs, cues, labels):
    assert (text_pairs > 0).all() and all((v > -1).all() for v in cues.values())
    text = text_pairs[:, 0].log() - text_pairs[:, 1].log()
    visual = {k: v[:, 0].log1p() - v[:, 1].log1p() for k, v in cues.items()}
    assert (text.sign() == (text_pairs[:, 0] - text_pairs[:, 1]).sign()).all()
    coarse = coarse_pairs[:, 0] - coarse_pairs[:, 1]
    detail = text_pairs[:, 0] - text_pairs[:, 1] - coarse
    wrong = text <= 0
    both = wrong & (coarse <= 0) & (detail <= 0)
    all_wrong = ~torch.stack([v > 0 for v in visual.values()]).any(0)
    counts = {}
    for name, mask in (('text_wrong', wrong), ('both_text_terms_wrong', both)):
        count = int(mask.sum())
        counts[name] = dict(pairs=count, all_visual_favor_wrong_or_tie=int((mask & all_wrong).sum()),
                            all_visual_wrong_fraction=float((mask & all_wrong).sum()) / count)
    weight = macro_weights(labels)
    return dict(queries=len(text), monotone_limits=counts,
                shared_scale={k:exact_scale_ceiling(text, v, weight) for k,v in visual.items()})


def main():
    OUT.mkdir(exist_ok=True)
    assert not (OUT / 'summary.json').exists()
    torch.set_num_threads(2)
    study, study_sha = archive(P / 'text-tangent-audit-v1')
    shape, shape_sha = archive(P / 'output-kernel-relations-v1')
    output = {}
    with study, shape:
        for split in SPLITS:
            full, sampled = data(study, split), data(shape, split)
            index = sampled['index']
            assert full['text'][index].equal(sampled['text']) and full['pairs'][index].equal(sampled['pairs'])
            assert full['labels'][index].equal(sampled['labels'])
            cues = {name: full['visual'][name][:,0] for name in ('raw','transport')}
            all_query = summarize(full['text'][:,0], full['coarse'][:,0], cues, full['labels'])
            subset_cues = {name: v[index] for name, v in cues.items()}
            subset_cues.update({name:sampled['visual'][name][:,0] for name in
                                ('visible_gram','null_gram','null_linear')})
            cohort = summarize(sampled['text'][:,0], sampled['coarse'][:,0], subset_cues, sampled['labels'])
            output[split] = dict(all_query_pairs=all_query, fixed_1024_query_pairs=cohort)
    report = dict(diagnostic_only=True, full_gallery_metrics=False, used_labels_for_analysis=True,
                  used_scale_for_inference=False, archives=dict(tangent=study_sha, patch_relations=shape_sha),
                  splits=output)
    result = OUT / 'summary.json'
    temporary = result.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report, indent=2))
    temporary.replace(result)
    digest = hashlib.sha256(result.read_bytes()).hexdigest()
    print('VERIFIED', digest, result.stat().st_size)
    for split, rows in output.items():
        print(split)
        for name, v in rows.items():
            print(name, v['monotone_limits'], 'headroom',
                  {k:round(100*x['single_scale_headroom'],6) for k,x in v['shared_scale'].items()})


if __name__ == '__main__':
    main()

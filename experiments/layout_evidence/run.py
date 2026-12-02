"""Compute all label-free responses before comparing diagnostic outcomes."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader

P = Path('/kaggle/working/clip-rank')
B = P / 'baseline-k8-sum-branch/package'
O = P / 'layout-evidence-v1'
sys.path.insert(0, str(B))
os.environ['SBIR_DATA_ROOT'] = str(P)
from native_clip import build_model
from image_data import Images
from original_data import load_split
from ablation_protocol import protocol
from reader import LayoutEvidence


def digest(model):
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def corr(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    den = a.norm() * b.norm()
    return float((a * b).sum() / den) if den > 0 else None


def auc(score, target):
    score, target = score.double().flatten(), target.bool().flatten()
    npos, nneg = int(target.sum()), int((~target).sum())
    if not npos or not nneg:
        return None
    order = score.argsort()
    _, counts = torch.unique_consecutive(score[order], return_counts=True)
    ends = counts.cumsum(0).double()
    ranks = torch.repeat_interleave(ends - (counts.double() - 1) / 2, counts)
    return float((ranks[target[order]].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def mean(x):
    return float(x.double().mean()) if x.numel() else None


@torch.inference_mode()
def main(split):
    start = time.time()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    q, g, ql, gl, coverage = load_split(split)
    sample = torch.load(P / 'semantic-bottleneck-v1' / (split + '-ap.pt'), weights_only=True)
    ix, paths = sample['indices'], sample['paths']
    q = q[ix]
    del g, ql, gl
    raw = torch.load(B / 'raw-text-bank.pt', map_location='cuda', weights_only=True)
    source = normalize(raw['source'].double(), dim=-1)
    native_cached = normalize(q.double(), dim=-1) @ source.T
    cosine, ids = native_cached.topk(8, -1)
    weights = (100 * cosine).softmax(-1)
    ck = torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt', map_location='cpu')
    model = build_model(ck.state_dict()).float().cuda().eval().requires_grad_(False)
    del ck
    expected = json.loads((B / 'config.json').read_text())['clip_parameter_sha256']
    assert digest(model) == expected
    reference = torch.load(P / 'layer-evidence-v1' / (split + '-sketch.pt'), weights_only=True)
    assert paths == reference['paths']
    reader = LayoutEvidence(model)
    scores = {k: [] for k in ('native', 'permuted', 'inverse')}
    profiles = {k: {} for k in ('permuted', 'inverse')}
    errors = {}
    natives = []
    for batch, pixels in enumerate(DataLoader(Images(paths), batch_size=32, num_workers=2, shuffle=False)):
        pixels = pixels.cuda()
        if batch == 0:
            errors = reader.verify(pixels)
        features, stats = reader(pixels)
        natives.append(features['native'].cpu())
        for name, feature in features.items():
            scores[name].append((normalize(feature.double(), dim=-1) @ source.T).cpu())
        for name, stat in stats.items():
            for key, value in stat.items():
                profiles[name].setdefault(key, []).append(value.cpu())
        if batch % 8 == 0:
            print('BATCH', split, batch, time.time() - start, errors, flush=True)
    native_features = torch.cat(natives)
    errors['archive_native_feature'] = float((native_features - reference['native']).abs().max())
    assert errors['archive_native_feature'] < 2e-6, errors
    assert digest(model) == expected
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    assert not torch.is_grad_enabled()
    scores = {k: torch.cat(v) for k, v in scores.items()}
    profiles = {name: {k: torch.cat(v) for k, v in items.items()} for name, items in profiles.items()}
    scores['layout_permuted'] = scores['native'] - scores['permuted']
    scores['layout_inverse'] = scores['native'] - scores['inverse']
    ids, weights, cosine = ids.cpu(), weights.cpu(), cosine.cpu()
    signals = dict(native_cosine=cosine, posterior=weights)
    for name in ('layout_permuted', 'layout_inverse'):
        signals[name] = scores[name].gather(1, ids)
    assert all(torch.isfinite(v).all() for v in scores.values())
    # Every observable and permutation is fixed before loading outcomes.
    roles = torch.load(P / 'concept-roles-v1' / (split + '-evidence.pt'), weights_only=True)
    assert paths == roles['paths'] and torch.equal(ix, roles['indices'])
    assert torch.equal(ids, roles['ids'])
    assert float((weights - roles['weights']).abs().max()) < 1e-12
    impact, truth = roles['impact'], roles['truth']
    match = ids == truth[:, None]
    present, covered = match.any(-1), truth >= 0
    lower = present & ~match[:, 0]
    non_tie = impact.abs() > 1e-5
    associations = {}
    for name, value in signals.items():
        associations[name] = dict(
            utility_pearson=corr(value, impact),
            utility_within_query_pearson=corr(value - value.mean(-1, keepdim=True), impact - impact.mean(-1, keepdim=True)),
            utility_within_rank_pearson=[corr(value[:, j], impact[:, j]) for j in range(8)],
            utility_positive_auc=auc(value[non_tie], impact[non_tie] > 0),
            exact_name_argmax_within_top8=mean(match[present].gather(1, value[present].argmax(-1)[:, None])),
            exact_name_argmax_when_rank2_8=mean(match[lower].gather(1, value[lower].argmax(-1)[:, None])),
            mean_by_group={k: mean(value[m]) for k, m in sample['groups'].items()})
    recognition = {}
    for name, value in scores.items():
        top = value.topk(8, -1).indices
        correct1 = top[:, 0] == truth
        correct8 = (top == truth[:, None]).any(-1)
        recognition[name] = dict(
            covered_count=int(covered.sum()), top1_covered=mean(correct1[covered]), top8_covered=mean(correct8[covered]),
            groups={k: dict(count=int(m.sum()), exact_top1=mean(correct1[m]), exact_top8=mean(correct8[m]))
                    for k, m in sample['groups'].items() if k != 'uncovered'})
    trajectory = {name: {key: dict(mean=value.double().mean(0).tolist(),
        group_mean={k: value[m].double().mean(0).tolist() for k, m in sample['groups'].items()})
        for key, value in items.items()} for name, items in profiles.items()}
    agreement = dict(concept_response_pearson=corr(scores['layout_permuted'], scores['layout_inverse']),
        selected_concept_response_within_query_pearson=corr(
            signals['layout_permuted'] - signals['layout_permuted'].mean(-1, keepdim=True),
            signals['layout_inverse'] - signals['layout_inverse'].mean(-1, keepdim=True)),
        all601_argmax_agreement=mean(scores['layout_permuted'].argmax(-1) == scores['layout_inverse'].argmax(-1)))
    torch.save(dict(paths=paths, indices=ix, ids=ids, scores=scores, signals=signals,
                    profiles=profiles, impact=impact, truth=truth, permutation=reader.permutation.cpu()),
               O / (split + '-evidence.pt'))
    report = dict(split=split, sampled_queries=len(q), full_benchmark=False, diagnostic_only=True,
        associations=associations, recognition=recognition, trajectories=trajectory, permutation_agreement=agreement,
        controls=errors, parameter_sha256=expected, coverage=coverage, protocol=protocol(),
        signals_fixed_before_labels=True, training=False, gradients=False, input_image_augmentation=False,
        internal_layout_intervention_for_diagnosis=True, augmentation_averaging=False, ensemble=False,
        inference_rule_fitted=False, seconds=time.time() - start,
        interpretation_limit='Layout sensitivity does not establish semantic shape understanding or a deployable weighting rule.')
    (O / (split + '.json')).write_text(json.dumps(report, indent=2))
    print('COMPLETE', split, json.dumps(dict(associations=associations, recognition=recognition,
        permutation_agreement=agreement, controls=errors)), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])

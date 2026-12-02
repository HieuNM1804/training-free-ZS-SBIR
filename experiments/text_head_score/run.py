"""Separate shared affine bias from normalization using frozen public assets."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time
import torch
from torch.nn.functional import normalize
P = Path('/kaggle/working/clip-rank')
B = P / 'baseline-k8-sum-branch/package'
O = P / 'text-head-score-v1'
sys.path.insert(0, str(B))
os.environ['SBIR_DATA_ROOT'] = str(P)
from original_data import load_split
from predict import load_model
from ablation_protocol import protocol
from diagnostics import per_query_metrics
from vector_query import vector_query


def summary(x):
    x = x.double().flatten()
    return dict(count=x.numel(), mean=float(x.mean()), mean_absolute=float(x.abs().mean()),
                minimum=float(x.min()), maximum=float(x.max())) if x.numel() else dict(count=0)


def corr(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    den = a.norm() * b.norm()
    return float((a * b).sum() / den) if den > 0 else None


@torch.inference_mode()
def main(split):
    start = time.time()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    expected = {'raw-text-bank.pt': 'c7ef4b484b47cac539b3127a4f19c7eda3ea48efd7892f4e7e761d43950a0b1e',
                'constants.pt': '99a2b9a85fa78dc4892fcfcb4a13dc312b89f073e52a3afaeeb81469d8fcb7e1',
                'words.json': '040a40ea2822acfdc9a6d7af26203bf0c12677df1c362f74e518ecdd1bc52fd3'}
    for filename, value in expected.items():
        assert hashlib.sha256((B / filename).read_bytes()).hexdigest() == value, filename
    headfile = P / 'head-geometry-v1/evidence.pt'
    manifest = json.loads((P / 'head-geometry-v1/source-manifest.json').read_text())
    head_report = json.loads((P / 'head-geometry-v1/report.json').read_text())
    assert head_report['parameter_sha256'] == json.loads((B / 'config.json').read_text())['clip_parameter_sha256']
    head = torch.load(headfile, weights_only=True, map_location='cuda')
    raw = torch.load(B / 'raw-text-bank.pt', weights_only=True, map_location='cuda')
    source = normalize(raw['source'].double(), dim=-1)
    y = head['text']['source']['native'].double()
    b = head['bias']
    radii = y.norm(dim=-1)
    errors = dict(source_direction=float((normalize(y, dim=-1) - source).abs().max()))
    assert errors['source_direction'] < 1e-6, errors
    # Reconstruct the original direction using its native raw norm; the tiny
    # fp32 normalization discrepancy is recorded above, not silently optimized.
    represented_y = source * radii[:, None]
    no_bias = source - b / radii[:, None]
    banks = dict(native=source, remove_bias_keep_norm=no_bias,
                 remove_bias_renormalize=normalize(no_bias, dim=-1),
                 shared_norm=represented_y / radii.mean())
    q, g, ql, gl, coverage = load_split(split)
    sample = torch.load(P / 'semantic-bottleneck-v1' / (split + '-ap.pt'), weights_only=True)
    ix, paths, groups = sample['indices'], sample['paths'], sample['groups']
    q, ql = q[ix], ql[ix]
    unit_q = normalize(q.double(), dim=-1)
    scores = {name: unit_q @ bank.T for name, bank in banks.items()}
    offset = (unit_q @ b)[:, None] / radii[None]
    errors['additive_reconstruction'] = float((scores['remove_bias_keep_norm'] + offset - scores['native']).abs().max())
    centered_common = unit_q @ ((represented_y - b) / radii.mean()).T
    errors['common_norm_row_offset'] = float((scores['shared_norm'] - centered_common - (unit_q @ b)[:, None] / radii.mean()).abs().max())
    errors['common_norm_softmax'] = float(((100 * scores['shared_norm']).softmax(-1) - (100 * centered_common).softmax(-1)).abs().max())
    assert max(errors[k] for k in ('additive_reconstruction', 'common_norm_row_offset', 'common_norm_softmax')) < 1e-12, errors
    assert torch.equal(scores['shared_norm'].argsort(-1), centered_common.argsort(-1))
    base = load_model('cuda')
    outputs, ids_by, weights_by = {}, {}, {}
    for name, score in scores.items():
        values, ids = score.topk(8, -1)
        weights = (100 * values).softmax(-1)
        p = torch.zeros_like(score).scatter_(1, ids, weights)
        outputs[name] = vector_query(base, q, p)
        ids_by[name], weights_by[name] = ids.cpu(), weights.cpu()
    # Construction is complete. Diagnostic names and utility are loaded below.
    roles = torch.load(P / 'concept-roles-v1' / (split + '-evidence.pt'), weights_only=True)
    assert paths == roles['paths'] and torch.equal(ix, roles['indices'])
    assert torch.equal(ids_by['native'], roles['ids'])
    assert float((weights_by['native'] - roles['weights']).abs().max()) < 1e-12
    truth = roles['truth'].cuda()
    covered = truth >= 0
    native = scores['native'][covered]
    target = truth[covered]
    mask = native.clone()
    mask.scatter_(1, target[:, None], -torch.inf)
    wrong = mask.argmax(-1)
    rr = torch.arange(len(target), device='cuda')
    total_margin = native[rr, target] - native[rr, wrong]
    bias = offset[covered]
    bias_margin = bias[rr, target] - bias[rr, wrong]
    decomposition = dict(total=summary(total_margin), bias=summary(bias_margin),
        remainder=summary(total_margin - bias_margin),
        bias_helps_fraction=float((bias_margin > 0).double().mean()),
        bias_hurts_fraction=float((bias_margin < 0).double().mean()),
        fixed_native_competitor_sign_changed_fraction=float(((total_margin > 0) != (total_margin - bias_margin > 0)).double().mean()),
        bias_margin_on_native_errors=summary(bias_margin[total_margin < 0]),
        norm=summary(radii), bias_alignment=summary(unit_q @ b))
    selected_offset = offset.gather(1, roles['ids'].cuda()).cpu()
    utility = roles['impact']
    association = dict(offset_utility_pearson=corr(selected_offset, utility),
        offset_utility_within_query=corr(selected_offset - selected_offset.mean(-1, keepdim=True), utility - utility.mean(-1, keepdim=True)))
    metric = per_query_metrics()
    results, saved = [], {}
    native_correct = ids_by['native'][:, 0].cuda() == truth
    for name, output in outputs.items():
        ap, pr, mk, pk = metric(output, g, ql, gl, split)
        saved[name] = dict(ap=ap, precision=pr)
        delta = ap - saved['native']['ap']
        ids = ids_by[name].cuda()
        correct = ids[:, 0] == truth
        row = dict(condition=name, mAP=float(ap.mean()), precision=float(pr.mean()), map_k=mk, p_k=pk,
            delta_native=float(delta.mean()), paired_query_se=float(delta.std() / len(delta)**.5),
            top1_covered=float(correct[covered].float().mean()),
            top8_covered=float((ids[covered] == truth[covered, None]).any(-1).float().mean()),
            fixed_wrong=int((covered & ~native_correct & correct).sum()),
            broke_correct=int((covered & native_correct & ~correct).sum()),
            groups={k:dict(count=int(m.sum()), mAP=float(ap[m].mean()), delta=float(delta[m].mean())) for k,m in groups.items()})
        results.append(row)
        print('RESULT', split, json.dumps(row), flush=True)
    torch.save(dict(paths=paths, indices=ix, ids=ids_by, weights=weights_by, results=saved,
        bias_margin=bias_margin.cpu(), total_margin=total_margin.cpu(), truth=truth.cpu(),
        source_radii=radii.cpu(), selected_offset=selected_offset), O / (split + '-evidence.pt'))
    report = dict(split=split, sampled_queries=len(q), gallery=len(g), full_benchmark=False, diagnostic_only=True,
        results=results, decomposition=decomposition, associations=association, controls=errors,
        baseline_asset_hashes=expected, head_evidence_sha256=hashlib.sha256(headfile.read_bytes()).hexdigest(),
        head_source_manifest=manifest, parameter_sha256=head_report['parameter_sha256'], coverage=coverage, protocol=protocol(),
        training=False, gradients=False, augmentation=False, ensemble=False, labels_input_to_method=False,
        gallery_population_statistics=False, parameters_selected_on_unseen=False, seconds=time.time() - start)
    (O / (split + '.json')).write_text(json.dumps(report, indent=2))
    print('COMPLETE', split, json.dumps(dict(decomposition=decomposition, associations=association, controls=errors)), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])

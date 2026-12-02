"""Distinguish eligible fixed-text projections from population diagnostics."""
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
O = P / 'subspace-alignment-v1'
sys.path.insert(0, str(B))
os.environ['SBIR_DATA_ROOT'] = str(P)
from original_data import load_split
from ablation_protocol import protocol
from native_posterior import NativePosterior
from diagnostics import per_query_metrics
from subspace_geometry import basis, rotation, projected


@torch.inference_mode()
def main(split):
    start = time.time()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    expected_bank = 'c7ef4b484b47cac539b3127a4f19c7eda3ea48efd7892f4e7e761d43950a0b1e'
    assert hashlib.sha256((B / 'raw-text-bank.pt').read_bytes()).hexdigest() == expected_bank
    bank = torch.load(B / 'raw-text-bank.pt', weights_only=True, map_location='cuda')
    text = normalize(bank['target'].double(), dim=-1)
    linear, mu, sl = basis(text, rank=50, tangent=False)
    tangent, _, st = basis(text, rank=50, tangent=True)
    orthogonal_mu = float((mu @ tangent).abs().max())
    assert orthogonal_mu < 1e-12
    q_all, g_raw, ql_all, gl, coverage = load_split(split)
    sample = torch.load(P / 'semantic-bottleneck-v1' / (split + '-ap.pt'), weights_only=True)
    ix, paths, groups = sample['indices'], sample['paths'], sample['groups']
    q, ql = q_all[ix], ql_all[ix]
    q_all = normalize(q_all.double(), dim=-1)
    x, g = normalize(q.double(), dim=-1), normalize(g_raw.double(), dim=-1)
    gallery_mean = g.mean(0)
    query_mean = q_all.mean(0)
    hg, eg = rotation(gallery_mean, mu)
    hq, eq = rotation(query_mean, mu)
    xh, gh = x @ hg, g @ hg
    errors = dict(tangent_mean_orthogonality=orthogonal_mu,
        common_rotation_cosine=float((x[:32] @ g[:64].T - xh[:32] @ gh[:64].T).abs().max()))
    assert errors['common_rotation_cosine'] < 1e-12
    def project_pair(a, b, name):
        qa, ea = projected(a, tangent, mu)
        gb, eb = projected(b, tangent, mu)
        errors[name + '_logmap_scalar_cancellation'] = max(ea, eb)
        return qa.float(), gb.float()
    reference = NativePosterior(torch.load(B / 'constants.pt', weights_only=True, map_location='cuda'), bank['source'], 100.)(q)
    pairs = dict(native_posterior=(reference, g_raw), raw_image=(q, g_raw),
        text_linear_inductive=(normalize(x @ linear, dim=-1).float(), normalize(g @ linear, dim=-1).float()),
        text_tangent_inductive=project_pair(x, g, 'no_rotation'),
        gallery_rotation_transductive=project_pair(xh, gh, 'gallery_rotation'),
        separate_rotations_transductive=project_pair(x @ hq, gh, 'separate_rotations'))
    # A fixed duplicate changes the gallery population, not the compared pair.
    duplicate_mean = (g.sum(0) + len(g) * g[0]) / (2 * len(g))
    hd, _ = rotation(duplicate_mean, mu)
    changed = normalize((x[:32] @ hd) @ tangent, dim=-1) @ normalize((g[:64] @ hd) @ tangent, dim=-1).T
    original = normalize(xh[:32] @ tangent, dim=-1) @ normalize(gh[:64] @ tangent, dim=-1).T
    dependence = dict(duplicate='Append gallery[0] len(gallery) times; no labels or score-based selection',
        fixed_pair_max_change=float((changed - original).abs().max()),
        fixed_pair_mean_absolute_change=float((changed - original).abs().mean()))
    # Every basis, rotation, and score representation is fixed before outcomes.
    metric = per_query_metrics()
    results, saved = [], {}
    for name, (query, gallery) in pairs.items():
        ap, pr, mk, pk = metric(query, gallery, ql, gl, split)
        saved[name] = dict(ap=ap, precision=pr)
        delta = ap - saved['native_posterior']['ap']
        transductive = name.endswith('_transductive')
        row = dict(condition=name, inductive=not transductive, diagnostic_population_alignment=transductive,
            mAP=float(ap.mean()), precision=float(pr.mean()), map_k=mk, p_k=pk,
            delta_native=float(delta.mean()), paired_query_se=float(delta.std() / len(delta)**.5),
            groups={k:dict(count=int(m.sum()), mAP=float(ap[m].mean()), delta=float(delta[m].mean())) for k,m in groups.items()})
        results.append(row)
        print('RESULT', split, json.dumps(row), flush=True)
    torch.save(dict(paths=paths, indices=ix, results=saved, text_linear_basis=linear.cpu(), text_tangent_basis=tangent.cpu(),
        text_mean=mu.cpu(), gallery_mean=gallery_mean.cpu(), query_mean=query_mean.cpu(),
        gallery_rotation=hg.cpu(), query_rotation=hq.cpu(), singular_linear=sl.cpu(), singular_tangent=st.cpu()),
        O / (split + '-evidence.pt'))
    report = dict(split=split, sampled_queries=len(q), query_population=len(q_all), gallery=len(g),
        full_benchmark=False, diagnostic_only=True, rank=50, vocabulary=601, results=results,
        controls=errors, gallery_rotation_controls=eg, query_rotation_controls=eq,
        population_dependence=dependence, coverage=coverage, protocol=protocol(),
        baseline_bank_sha256=expected_bank, training=False, gradients=False, augmentation=False, ensemble=False,
        labels_input_to_scores=False, parameters_selected_on_unseen=False,
        population_dependent_variants_eligible_for_final_method=False, seconds=time.time() - start,
        interpretation_limit='Adaptation of the CLAY geometry to a fixed public bank, not a full reproduction. Population rotations are analysis-only and never strict-inductive results.')
    (O / (split + '.json')).write_text(json.dumps(report, indent=2))
    print('COMPLETE', split, json.dumps(dict(controls=errors, population_dependence=dependence)), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])

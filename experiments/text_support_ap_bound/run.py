"""Diagnose how much AP can improve with the same top-eight text support."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys
import time

import torch
from torch.nn.functional import normalize

import reference_query as reference
from bounds import count_dominance, metrics_upper_bound, verify_small_rankings
from diagnostics import per_query_metrics

OUTPUT = Path(__file__).resolve().parent
MARGIN = 1e-5
BETA = 30.0
K = 8


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_text(model, sketches):
    directions = normalize(sketches.double(), dim=-1)
    directions = normalize(directions - (directions @ model.domain) @ model.domain.T, dim=-1)
    directions = normalize(directions - (directions @ model.common) @ model.common.T, dim=-1)
    whitened = normalize((directions @ model.input_basis) * model.input_scale, dim=-1)
    values, ids = (whitened @ model.atoms.T).topk(K, dim=-1)
    atoms = ((model.target @ model.output_basis) * model.output_scale) @ model.output_basis.T
    return values, ids, atoms


def summarize(bound, ap, labels, relevant):
    values = bound[:, 0]
    blocked = (bound[:, 2] > 1).double()
    return dict(
        map_upper=float(values.mean()), gap_from_baseline=float((values - ap).mean()),
        precision_upper=float(bound[:, 1].mean()),
        top1_provably_unreachable=float(blocked.mean()),
        top1_provably_unreachable_class_macro=float(torch.stack([blocked[labels == c].mean() for c in labels.unique()]).mean()),
        min_positive_rank_mean=float(bound[:, 2].mean()),
        no_relevant_in_ap_range=int((bound[:, 0] == 0).sum()),
        relevant_count_mean=float(relevant.mean()),
    )


@torch.inference_mode()
def run(split):
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    official = reference.protocol()
    config = json.loads((reference.B / 'config.json').read_text())
    assert sha(reference.B / 'constants.pt') == config['assets']['constants.pt']
    selected = torch.load(reference.B / 'constants.pt', map_location='cuda', weights_only=True)
    model = SimpleNamespace(**{n: t.double() for n, t in selected.items() if not n.startswith('rotation_')})
    del selected
    path = reference.P / 'concept-roles-v1' / f'{split}-evidence.pt'
    dependencies = json.loads((OUTPUT / 'dependencies.json').read_text())
    assert sha(path) == dependencies['cohorts'][split]
    assert sha(Path(reference.__file__)) == dependencies['reference_query']
    cohort = torch.load(path, weights_only=True, map_location='cpu')
    original, gallery, all_labels, gallery_labels, coverage = reference.load_split(split)
    indices = cohort['indices']
    assert len(indices.unique()) == len(indices) == 1024
    sketches = original[indices]
    values, ids, target_atoms = select_text(model, sketches)
    native = reference.query(model, sketches, K, BETA)
    weights = (BETA * values).softmax(-1)
    expected = normalize((target_atoms[ids] * weights[..., None]).sum(1), dim=-1).float()
    reconstruction_error = float((native - expected).abs().max())
    assert reconstruction_error < 1e-7, reconstruction_error
    normalized_gallery = normalize(gallery.double(), dim=-1)
    gallery_response = normalized_gallery @ target_atoms.T
    margin = MARGIN * float(target_atoms.norm(dim=-1).max())

    labels = all_labels[indices]
    gallery_labels = gallery_labels.cuda()
    ap, precision, ap_k, precision_k = per_query_metrics()(native, gallery, labels, gallery_labels, split)
    ap, precision = ap.double(), precision.double()
    ap_replay, precision_replay, _, _ = reference._retrieval_metrics(native[:17], gallery, labels[:17], gallery_labels, split)
    assert ap_replay == ap[:17].float().mean() and precision_replay == precision[:17].float().mean()
    results = {name: [] for name in ('unrestricted', 'monotone')}
    nontrivial = {name: [] for name in results}
    sample_row = None
    for i, columns in enumerate(ids):
        relevance = gallery_labels.eq(int(labels[i]))
        atom_scores = gallery_response[:, columns]
        prefix_scores = atom_scores.cumsum(-1) / torch.arange(1, K + 1, device='cuda')
        assert relevance.any()
        for name, scores in [('unrestricted', atom_scores), ('monotone', prefix_scores)]:
            pos, neg = count_dominance(scores, relevance, margin)
            nontrivial[name].append(pos.sum(dtype=torch.int64))
            results[name].append(metrics_upper_bound(pos, neg, ap_k, precision_k))
        if i == 0:
            sample_row = dict(atoms=atom_scores.cpu(), relevant=relevance.cpu(), margin=margin)
        if (i + 1) % 128 == 0:
            print('BOUNDS', split, i + 1, round(time.monotonic() - start, 1), flush=True)

    bounds = {name: torch.stack(rows).cpu() for name, rows in results.items()}
    for rows in bounds.values():
        assert torch.all(ap <= rows[:, 0] + 1e-7)
        assert torch.all(precision <= rows[:, 1] + 1e-7)
    assert torch.all(bounds['monotone'][:, 0] <= bounds['unrestricted'][:, 0] + 1e-12)
    relevant_count = torch.bincount(gallery_labels.cpu())[labels].double()
    rank_summary = {name: summarize(rows, ap, labels, relevant_count) for name, rows in bounds.items()}
    evidence = dict(
        bounds=bounds, ap=ap, precision=precision, labels=labels, indices=indices,
        selected_ids=ids.cpu(), relevant_count=relevant_count, sample_row=sample_row,
        strict_dominance_pair_counts={name: torch.stack(rows).cpu() for name, rows in nontrivial.items()},
    )
    evidence_path = OUTPUT / f'{split}-evidence.pt'
    torch.save(evidence, evidence_path)
    summary = dict(
        split=split, beta=BETA, k=K, queries=len(indices), gallery=len(gallery),
        official_split_coverage=coverage, protocol=official, map_k=ap_k, p_k=precision_k,
        baseline_AP=float(ap.mean()), baseline_precision=float(precision.mean()),
        reconstruction_error=reconstruction_error, bounds=rank_summary,
        evidence_sha256=sha(evidence_path), diagnostic_only=True, full_benchmark=False,
        positive_gap=MARGIN, training=False, labels_used_only_for_diagnosis=True,
        runtime_seconds=time.monotonic() - start,
    )
    (OUTPUT / f'{split}.json').write_text(json.dumps(summary, indent=2))
    print('COMPLETE', split, json.dumps(rank_summary), flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['--verify']:
        torch.set_num_threads(1)
        print('VERIFIED', verify_small_rankings(), flush=True)
    else:
        for arg in sys.argv[1:]:
            run(arg)

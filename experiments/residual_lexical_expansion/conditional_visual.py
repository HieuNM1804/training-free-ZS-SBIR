"""Does visual evidence separate relevant photos after bracketing their text scores?"""
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import numpy as np
import torch
from torch.nn.functional import normalize

from evaluate import HERE, ROOT, reference, save_tensor, sha
from expansion import frame, project
from matched_scores import contrast, matched_null, matched_triplets, orthogonal_cosine
from public_tasks import source_geometry


SCORES = ("text", "native", "calibrated", "span", "residual", "matched_null")


def reference_brackets(scores, relevant, included, triplet):
    """Check boundary choice by directly scanning all irrelevant gallery observations."""
    positive, lower, upper = triplet
    negative_scores = scores[included[~relevant[included]]]
    for j in range(0, len(positive), max(1, len(positive) // 4)):
        pivot = scores[positive[j]]
        assert scores[lower[j]] == negative_scores[negative_scores < pivot].max()
        assert scores[upper[j]] == negative_scores[negative_scores > pivot].min()
    possible = scores[included[relevant[included]]]
    count = int(((possible > negative_scores.min()) & (possible < negative_scores.max())).sum()) if len(negative_scores) else 0
    assert count == len(positive)


def summaries(data):
    result = {}
    valid = data["counts"] > 0
    if not valid.any():
        return dict(usable_queries=0, bracketed_positives=0)
    y = data["labels"][valid]
    wins = data["concordance"][valid]
    margins = data["margin"][valid]
    classes, inverse = np.unique(y, return_inverse=True)
    class_size = np.bincount(inverse)
    bootstrap = np.random.default_rng(415).integers(len(classes), size=(5000, len(classes)))
    for j, name in enumerate(SCORES):
        result[name] = dict(concordance=float(wins[:, j].mean()), interpolated_margin=float(margins[:, j].mean()))
    differences = {}
    for other in ("text", "calibrated", "native", "matched_null"):
        contrast_win = wins[:, SCORES.index("residual")] - wins[:, SCORES.index(other)]
        totals = np.bincount(inverse, weights=contrast_win)
        draws = totals[bootstrap].sum(axis=1) / class_size[bootstrap].sum(axis=1)
        differences[other] = dict(query_mean=float(contrast_win.mean()), class_macro=float((totals / class_size).mean()),
                                  class_cluster_CI95=np.quantile(draws, [.025, .975]).tolist())
    return dict(usable_queries=len(y), classes=len(classes), bracketed_positives=int(data["counts"].sum()),
                methods=result, residual_minus=differences)


@torch.inference_mode()
def run(split, base):
    primary = json.loads((HERE / (split + ".json")).read_text())
    snapshot = HERE / (split + "-evidence.pt")
    assert sha(snapshot) == primary["evidence_sha256"]
    earlier = torch.load(snapshot, weights_only=True, map_location="cpu")["diagnostic"]
    indices = earlier["indices"]
    sketch, photos, labels, target, coverage = reference.load_split(split)
    assert coverage == primary["coverage"] and labels[indices].equal(earlier["labels"])
    raw = sketch[indices]
    q = reference.query(base, raw, k=8, beta=30.)
    text_scores = (q @ photos.T).double()
    native = normalize(raw.double(), dim=1) @ normalize(photos.double(), dim=1).T
    u = source_geometry(raw, base)
    z = source_geometry(photos, base)
    _, _, basis, visible, residual = frame(u, base.atoms)
    rng = np.random.default_rng(4903)
    perm = torch.tensor(rng.permutation(u.size(1)), device=u.device)
    signs = torch.tensor(rng.choice([-1., 1.], size=u.size(1)), device=u.device)
    null_basis = matched_null(u, basis, perm, signs)
    null_r = u - project(u, null_basis)
    energy_error = float((residual.norm(dim=1) - null_r.norm(dim=1)).abs().max())
    orthogonality_error = float((null_basis.mT @ null_basis - basis.mT @ basis).abs().max())
    assert max(energy_error, orthogonality_error) < 1e-10
    outputs = {}
    for region in ("gallery", "precision_cutoff"):
        outputs[region] = dict(labels=labels[indices].numpy(), counts=np.zeros(len(indices), dtype="int64"),
                               concordance=np.full((len(indices), len(SCORES)), np.nan),
                               margin=np.full((len(indices), len(SCORES)), np.nan))
    for i, original in enumerate(indices):
        projected = z @ basis[i]
        span_norm = projected.norm(dim=1)
        assert span_norm.min() > 1e-8 and visible[i].norm() > 1e-8
        span_scores = (z @ visible[i]) / (visible[i].norm() * span_norm)
        scores = torch.stack((text_scores[i], native[i], z @ u[i], span_scores,
                              orthogonal_cosine(z, basis[i], residual[i]),
                              orthogonal_cosine(z, null_basis[i], null_r[i]))).cpu().numpy()
        assert np.isfinite(scores).all()
        keep = np.ones(len(photos), dtype=bool)
        keep[earlier["excluded_gallery_rows"][i].numpy()] = False
        kept = np.flatnonzero(keep)
        order = kept[np.argsort(-scores[0, kept], kind="stable")]
        relevant = (target == labels[original]).numpy()
        for region, included in (("gallery", kept), ("precision_cutoff", order[:primary["p_k"]])):
            triplets = matched_triplets(scores[0], relevant, included)
            if i % 32 == 0:
                reference_brackets(scores[0], relevant, included, triplets)
            n = len(triplets[0])
            out = outputs[region]
            out["counts"][i] = n
            if n:
                out["concordance"][i], out["margin"][i] = contrast(scores, triplets)
    evidence = HERE / (split + "-conditional.pt")
    tensors = {region: {k: torch.from_numpy(v) for k, v in out.items()} for region, out in outputs.items()}
    save_tensor(dict(indices=indices, regions=tensors), evidence)
    result = dict(split=split, diagnostic_only=True, eligible_for_method_table=False, queries=len(indices),
                  donor_exclusions_reused=True, cutoff=primary["p_k"], source_evidence_sha256=sha(snapshot),
                  participant_evidence_sha256=sha(evidence), max_energy_error=energy_error,
                  max_orthogonality_error=orthogonality_error, brute_force_queries_per_region=16,
                  regions={k: summaries(v) for k, v in outputs.items()})
    file = HERE / (split + "-conditional.json")
    tmp = file.with_suffix(".partial")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
    tmp.replace(file)
    print(split, {k: v["methods"]["residual"]["concordance"] for k, v in result["regions"].items()}, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    meta = json.loads((reference.B / "config.json").read_text())
    assert all(sha(reference.B / n) == h for n, h in meta["assets"].items())
    base = SimpleNamespace(**{k: v.double() for k, v in torch.load(reference.B / "constants.pt", map_location="cuda", weights_only=True).items() if not k.startswith("rotation_")})
    for requested in sys.argv[1:]:
        assert requested in ("sketchy_1", "sketchy_2", "tuberlin")
        assert not (HERE / (requested + "-conditional.json")).exists()
        run(requested, base)

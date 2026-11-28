"""Ablate upper and lower score levels of the existing 64-neighbor operator."""

import argparse
import json
from pathlib import Path

import torch

from gain_budget import GROUPS, replay, sha
from geometry import neighbors, p, read

ARMS = ("semantic", "upper_only", "lower_only", "rgb64")


def average_operator(ids):
    n, k = ids.shape
    ptr = torch.arange(0, (n + 1) * k, k, device=ids.device, dtype=torch.long)
    values = torch.full((n * k,), 1 / k, device=ids.device, dtype=torch.float64)
    # Each CSR row contains distinct gallery indices. Sorting preserves the mean.
    return torch.sparse_csr_tensor(ptr, ids.sort(1).values.flatten(), values,
                                   size=(n, n), device=ids.device)


def aggregate(metrics, selected):
    means = {key: (100 * x[selected].mean(0)) for key, x in metrics.items()}
    y0, yh, yl, y1 = [means[k] for k in ARMS]
    upper = ((yh - y0) + (y1 - yl)) / 2
    lower = ((yl - y0) + (y1 - yh)) / 2
    if not torch.allclose(upper + lower, y1 - y0, atol=1e-10, rtol=0):
        raise ValueError("Level contributions do not reconstruct the observed gain")
    return {"queries": int(selected.sum()), "metrics": {k: v.tolist() for k, v in means.items()},
            "upper_contribution": upper.tolist(), "lower_contribution": lower.tolist(),
            "interaction": (y1 - yh - yl + y0).tolist()}


@torch.inference_mode()
def main(split):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    evidence_path = p / f"gain-budget-{split}.pt"
    reference = json.loads(evidence_path.with_suffix(".json").read_bytes())
    if sha(evidence_path) != reference["tensor_sha256"]:
        raise ValueError("The reference runs differ")
    archive = torch.load(evidence_path, weights_only=True, map_location="cpu")
    photo_ids, query_ids = archive["gallery_ids"], archive["query_ids"]
    photo_classes, query_classes = archive["gallery_labels"], archive["query_labels"]
    class_names = json.loads((p / "classes.json").read_bytes())[split]
    yn, native, _ = read("photo")
    sn, original, flip = read("sketch")
    for indices, names, expected in ((photo_ids, yn, photo_classes), (query_ids, sn, query_classes)):
        if [names[i] for i in indices.tolist()] != [class_names[i] for i in expected.tolist()]:
            raise ValueError("The cache and reference have different image order")
    labels = archive["original_KD"]
    source = torch.load(p / "drawing.pt", weights_only=True).cuda()
    target = torch.load(p / "photo.pt", weights_only=True).cuda()
    model = torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt", map_location="cuda")
    tau = float(model.logit_scale.exp())
    del model
    v = native[photo_ids]
    bank = (tau * (v @ target.T)).softmax(1)
    q = ((tau * (original[query_ids] @ source.T)).softmax(1)
         + (tau * (flip[query_ids] @ source.T)).softmax(1)) / 2
    ids = neighbors(v)
    operator = average_operator(ids)
    smooth = torch.cat([bank[ix].double().mean(1).float() for ix in ids.split(96)])
    rank_count = 200 if split == "sketchy_2" else len(bank)
    cosine = torch.linspace(.75, -.75, rank_count)
    features = torch.stack((cosine, (1-cosine.square()).sqrt()), dim=1)
    vector = torch.tensor([[1., 0.]])
    rows = {name: [] for name in ARMS}
    endpoint_error = 0.
    identity_error = 0.
    # Standard forward error bound for two float32 positive dot products and the bank rounding.
    unit = torch.finfo(bank.dtype).eps / 2
    gamma = bank.shape[1] * unit / (1 - bank.shape[1] * unit)
    for i in range(0, len(q), 192):
        sl = slice(i, i+192)
        raw = q[sl] @ bank.T.contiguous()
        endpoint = q[sl] @ smooth.T.contiguous()
        threshold = raw.topk(65, dim=1).values[:, -1:]
        raw64 = raw.double()
        upper = (raw64 - threshold.double()).clamp(min=0)
        update = (operator @ upper.T.contiguous()).T - upper
        # Use float64 for the intervened ranks and canonical float32 endpoint ranks.
        upper_scores = raw64 + update
        lower_scores = (operator @ (raw64 - upper).T.contiguous()).T + upper
        reconstructed = lower_scores + update
        direct = (operator @ raw64.T.contiguous()).T
        identity_error = max(identity_error, (direct - reconstructed).abs().max().item())
        endpoint_error = max(endpoint_error, (reconstructed - endpoint).abs().max().item())
        relative_bound = (2 * gamma + 2 * unit) / (1 - gamma)
        if not torch.allclose(reconstructed, endpoint.double(), rtol=relative_bound, atol=1e-13):
            raise ValueError(f"The original float32 endpoint exceeds the dot-product error bound: {endpoint_error}")
        if not torch.isfinite(reconstructed).all() or identity_error > 1e-12:
            raise ValueError(f"The float64 score identity changed by {identity_error}")
        for name, scores in zip(ARMS, (raw, upper_scores, lower_scores, endpoint), strict=True):
            rank = scores.topk(rank_count, dim=1).indices
            rows[name].append(replay(rank, query_classes[sl], photo_classes, split, vector, features))
    rows = {k: torch.cat(v) for k, v in rows.items()}
    for name in ("semantic", "rgb64"):
        if not torch.allclose(rows[name], labels[name].double(), rtol=0, atol=2e-6):
            raise ValueError(f"The endpoint {name} differs from the previous per-query run")
    group = archive["groups"]
    summary = {"split": split, "seed": 42, "code_sha256": sha(Path(__file__)),
               "kd_file_sha256": sha(p / "kd_eval.py"), "reference_tensor": reference["tensor_sha256"],
               "global": aggregate(rows, torch.ones_like(group, dtype=torch.bool)),
               "groups": {name: aggregate(rows, group == j) for j, name in enumerate(GROUPS)},
               "max_error_vs_original_float32": endpoint_error, "max_error_of_float64_identity": identity_error,
               "n": len(q), "gallery": len(v)}
    out_path = p / f"score-levels-{split}.pt"
    torch.save({"query_ids": query_ids, "original_KD": rows}, out_path)
    summary["tensor_sha256"] = sha(out_path)
    out_path.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["global"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    main(parser.parse_args().split)

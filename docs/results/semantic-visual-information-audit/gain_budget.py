"""Partition full original KD gains, and certify the ceiling of changing only the first 64 ranks."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from geometry import neighbors, p, read
from kd_eval import _retrieval_metrics


GROUPS = ("hit1", "miss1_hit64", "miss64")
ARMS = ("semantic", "rgb64", "best_prefix64")


def all_paths(role):
    return sorted(path for part in range(4) for path in torch.load(
        p / f"{role}-{part}.pt", weights_only=True
    )[0])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_ids(photo_paths, sketch_paths):
    lookup = {(Path(f).parent.name, Path(f).stem): i for i, f in enumerate(photo_paths)}
    if len(lookup) != len(photo_paths):
        raise ValueError("Repeated photo identity")
    result = []
    for f in sketch_paths:
        path = Path(f)
        stem, sep, redraw = path.stem.rpartition("-")
        if not sep or not redraw.isdigit():
            raise ValueError(f"Unrecognized sketch source {path}")
        result.append(lookup[path.parent.name, stem])
    return torch.tensor(result)


def replay(order, query_classes, gallery_classes, split, query_vector, ordered_features):
    rows = []
    for perm, label in zip(order.cpu(), query_classes, strict=True):
        ap, precision, map_k, p_k = _retrieval_metrics(query_vector, ordered_features, label[None],
                                                      gallery_classes[perm], split)
        expected = (200, 200) if split == "sketchy_2" else (0, 100)
        if (map_k, p_k) != expected:
            raise ValueError("KD cutoffs changed")
        rows.append(torch.stack((ap, precision)))
    return torch.stack(rows).double()


@torch.inference_mode()
def main(split):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    classes = json.loads((p / "classes.json").read_text())[split]
    yn, v, _ = read("photo")
    sn, x, flip = read("sketch")
    gi = [i for i, c in enumerate(yn) if c in classes]
    qi = [i for i, c in enumerate(sn) if c in classes]
    photos, sketches = all_paths("photo"), all_paths("sketch")
    photo_paths, sketch_paths = [photos[i] for i in gi], [sketches[i] for i in qi]
    own = source_ids(photo_paths, sketch_paths).cuda()
    y = torch.tensor([classes.index(sn[i]) for i in qi])
    labels = torch.tensor([classes.index(yn[i]) for i in gi])
    if not torch.equal(labels[own.cpu()], y):
        raise ValueError("Source identities do not match the official class")
    target = torch.load(p / "photo.pt", weights_only=True).cuda()
    source = torch.load(p / "drawing.pt", weights_only=True).cuda()
    model = torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt", map_location="cuda")
    tau = float(model.logit_scale.exp())
    del model
    v = v[gi]
    bank = (tau * (v @ target.T)).softmax(1)
    q = ((tau * (x[qi] @ source.T)).softmax(1) + (tau * (flip[qi] @ source.T)).softmax(1)) / 2
    n = neighbors(v)
    smoothed = torch.cat([bank[ix].double().mean(1).float() for ix in n.split(96)])
    rank_count = 200 if split == "sketchy_2" else len(gi)
    cosine = torch.linspace(.75, -.75, rank_count)
    feature = torch.stack((cosine, (1-cosine.square()).sqrt()), dim=1)
    vector = torch.tensor([[1., 0.]])
    if not (torch.nn.functional.cosine_similarity(vector, feature).diff() < 0).all():
        raise ValueError("Replay vectors do not give a strict order")
    gl = labels.cuda()
    rows = {name: [] for name in ARMS}
    masks, first64 = [], []
    for i in range(0, len(q), 192):
        sl = slice(i, i+192)
        s = q[sl] @ bank.T.contiguous()
        raw = s.topk(rank_count, dim=1).indices
        alt = (q[sl] @ smoothed.T.contiguous()).topk(rank_count, dim=1).indices
        pos = gl[raw[:, :64]] == y[sl].cuda()[:, None]
        best = raw.clone()
        best[:, :64] = raw[:, :64].gather(1, pos.long().argsort(dim=1, descending=True, stable=True))
        for key, order in (("semantic", raw), ("rgb64", alt), ("best_prefix64", best)):
            rows[key].append(replay(order, y[sl], labels, split, vector, feature))
        s.scatter_(1, own[sl, None], -torch.inf)
        head = s.argsort(dim=1, descending=True, stable=True)[:, :64]
        good = gl[head] == y[sl].cuda()[:, None]
        masks.append(torch.where(good[:, 0], 0, torch.where(good.any(1), 1, 2)).cpu())
        first64.append(good.sum(1).cpu())
    measured = {k: torch.cat(vv) for k, vv in rows.items()}
    group, positives = torch.cat(masks), torch.cat(first64)
    delta = measured["rgb64"] - measured["semantic"]
    capacity = measured["best_prefix64"] - measured["semantic"]
    if (capacity[:, 0] < -2e-6).any() or capacity[:, 1].abs().max() != 0:
        raise ValueError("Prefix optimum or fixed P@K invariant failed")
    result = {}
    for j, key in enumerate(GROUPS):
        mask = group == j
        extrapolate = mask[:,None].double()
        result[key] = {
            "queries": int(mask.sum()),
            "mean_correct_photos_in_source_excluded_semantic_top64": float(positives[mask].double().mean()),
            "semantic": (100 * measured["semantic"][mask].mean(0)).tolist(),
            "rgb64": (100 * measured["rgb64"][mask].mean(0)).tolist(),
            "within_group_delta": (100 * delta[mask].mean(0)).tolist(),
            "whole_split_contribution": (100 * (delta * extrapolate).mean(0)).tolist(),
            "prefix64_ceiling_whole_split": (100 * (capacity * extrapolate).mean(0)).tolist(),
            "rgb64_exceeds_prefix_ap": int((delta[mask,0] > capacity[mask,0] + 2e-6).sum()),
        }
    global_delta = 100 * delta.mean(0)
    contributions = torch.tensor([g["whole_split_contribution"] for g in result.values()], dtype=torch.float64)
    if not torch.allclose(global_delta, contributions.sum(0), atol=1e-10, rtol=0):
        raise ValueError("The three partitions do not reconstruct the full KD change")
    output = p / f"gain-budget-{split}.pt"
    torch.save({"query_ids": torch.tensor(qi), "gallery_ids": torch.tensor(gi), "source_ids_in_gallery": own.cpu(),
                "query_labels": y, "gallery_labels": labels, "groups": group, "top64_hit_count": positives,
                "original_KD": measured}, output)
    summary = {"split": split, "seed": 42, "device": torch.cuda.get_device_name(), "queries": len(q),
               "gallery": len(gi), "groups": result, "global_KD_percents": {
                   k: (100 * vv.mean(0)).tolist() for k, vv in measured.items()},
               "global_delta": global_delta.tolist(), "tensor_sha256": sha(output),
               "code_sha256": sha(Path(__file__)), "kd_file_sha256": sha(p / "kd_eval.py"),
               "script_source": "Geometry and semantic scale identical to geometry.py on the refetched cache."}
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    main(parser.parse_args().split)

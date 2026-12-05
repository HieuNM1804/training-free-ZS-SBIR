"""Paired evaluation of class-token readouts under the repository's KD-SBIR metrics."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import tf_sbir.cls_patch_selectivity as method
import tf_sbir.data as split_data
import tf_sbir.metrics as metrics
from stage import HERE, SPLITS, digest, write_json


CANDIDATES = ("native", "selective", "uniform", "patch_delivery")


def source_hashes():
    files = [HERE / name for name in ("protocol.md", "seen_split.json", "stage.py", "encode.py", "evaluate.py")]
    files += [Path(module.__file__) for module in (method, split_data, metrics)]
    return {p.name: digest(p.read_bytes()) for p in files}


def load_split(out, split):
    directory = out / split
    ready = json.loads((directory / "ready.json").read_text())
    rows = json.loads((directory / "rows.json").read_text())
    assert digest("\n".join(rows).encode()) == ready["rows_sha256"]
    index = {p: i for i, p in enumerate(rows)}
    filled = torch.zeros(len(rows), dtype=torch.bool)
    fields = {}
    expected_code = digest(Path(method.__file__).read_bytes() + (HERE / "encode.py").read_bytes())
    for i in range(ready["through_chunk"]):
        names = json.loads((out / f"chunk-{i:04}.json").read_text())
        use = [k for k, p in enumerate(names) if p in index]
        if not use:
            continue
        cached = torch.load(out / "features" / f"{i:04}.pt", weights_only=True, mmap=True)
        assert cached["rows"] == names and cached["signature"][0] == expected_code
        assert cached["signature"][2] == digest("\n".join(names).encode())
        dest = [index[names[k]] for k in use]
        assert not filled[dest].any()
        filled[dest] = True
        for name, tensor in cached["features"].items():
            if name not in fields:
                fields[name] = torch.empty(len(rows), tensor.shape[1], dtype=tensor.dtype)
            fields[name][dest] = tensor[use]
    if len(index) != len(rows) or not filled.all():
        raise ValueError("Missing or duplicate feature rows.")
    groups = [name.split("/") for name in rows]
    class_names = list(dict.fromkeys(g[2] for g in groups))
    class_id = {name: i for i, name in enumerate(class_names)}
    labels = torch.tensor([class_id[g[2]] for g in groups])
    nq = sum(g[1] == "sketch" for g in groups)
    assert all(g[1] == "sketch" for g in groups[:nq]) and all(g[1] == "photo" for g in groups[nq:])
    return fields, labels, nq, class_names, ready["rows_sha256"]


def paired_interval(delta, query_labels):
    labels = query_labels.numpy()
    counts = np.bincount(labels)
    sums = np.bincount(labels, weights=delta.double().numpy())
    rng = np.random.default_rng(42)
    draws = rng.integers(len(counts), size=(5000, len(counts)))
    bootstrap = sums[draws].sum(1) / counts[draws].sum(1)
    return (100 * np.quantile(bootstrap, [0.025, 0.975])).tolist()


def per_image_features(fields):
    u = F.normalize(fields["native"].cuda(), dim=-1)
    b = F.normalize(fields["uniform"].cuda(), dim=-1)
    delivered = method.reject_reference(u, fields["no_patch"].cuda())
    selective = method.reject_reference(u, b)
    permuted = F.normalize(fields["permuted"].cuda(), dim=-1)
    control = method.matched_angle(u, permuted, selective)
    matched_error = ((u * control).sum(-1) - (u * selective).sum(-1)).abs().max().item()
    if matched_error > 1e-5:
        raise ValueError(f"Failed matched-angle verification: {matched_error}")
    features = {"native": u, "uniform": b, "patch_delivery": delivered, "selective": selective,
                "matched_permutation": control, "permuted": permuted}
    return features, matched_error


@torch.inference_mode()
def evaluate(out, split):
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    hashes = source_hashes()
    lock = None
    if split != "seen":
        lock = json.loads((out / "lock.json").read_text())
        if lock["source_sha256"] != hashes or lock["selection_split"] != "seen":
            raise ValueError("Unseen scoring requires an identical seen-only method lock.")
    fields, labels, nq, class_names, row_hash = load_split(out, split)
    ql, gl = labels[:nq], labels[nq:]
    features, angle_error = per_image_features(fields)
    modes = {key: (key, key) for key in features}
    for key in dict.fromkeys(["selective"] + ([lock["choice"]] if lock else [])):
        if key != "native":
            modes[key + "_query_only"] = (key, "native")
            modes[key + "_photo_only"] = ("native", key)
    map_k = 200 if split == "sketchy_2" else 0
    p_k = 200 if split == "sketchy_2" else 100
    device_ql, device_gl = ql.cuda(), gl.cuda()
    tables = {}
    anchors = []
    for name, (query_mode, photo_mode) in modes.items():
        queries = features[query_mode][:nq]
        gallery = features[photo_mode][nq:].T.contiguous()
        rows = []
        for batch_no, lo in enumerate(range(0, nq, 128)):
            scores = queries[lo:lo+128] @ gallery
            hi = lo + len(scores)
            truth = device_ql[lo:hi, None] == device_gl[None, :]
            if name == "native":
                pos = scores.masked_fill(~truth, -float("inf")).argmax(1, keepdim=True)
                neg = scores.masked_fill(truth, -float("inf")).argmax(1, keepdim=True)
                anchors.append((pos, neg))
            pos, neg = anchors[batch_no]
            pair_margin = scores.gather(1, pos) - scores.gather(1, neg)
            pos_sum = (scores * truth).sum(1)
            npos = truth.sum(1)
            mean_margin = pos_sum/npos - (scores.sum(1) - pos_sum)/(len(gl) - npos)
            # Use the original implementation for every query in every condition,
            # including its affine score mapping, top-k tie handling and AP denominator.
            pairs = list(zip(scores.cpu(), ql[lo:hi], strict=True))
            metrics2 = metrics.evaluate_batch(pairs, gl, map_k, p_k)
            rows.append(torch.cat((metrics2, pair_margin.cpu(), mean_margin[:, None].cpu()), dim=1))
        tables[name] = torch.cat(rows)
        print(split, name, (100*tables[name][:, :2].mean(0)).tolist(), flush=True)

    baseline = tables["native"]
    summary = {}
    for name, t in tables.items():
        delta = t[:, 0] - baseline[:, 0]
        was_wrong, now_right = baseline[:, 2] < 0, t[:, 2] > 0
        was_right, now_wrong = baseline[:, 2] > 0, t[:, 2] < 0
        summary[name] = {
            "mAP_pct": t[:, 0].mean().item()*100, "precision_pct": t[:, 1].mean().item()*100,
            "delta_mAP_pp": delta.mean().item()*100, "delta_mAP_95_class_bootstrap_pp": paired_interval(delta, ql),
            "mean_pos_minus_neg_cosine": t[:, 3].mean().item(), "mean_native_pair_margin": t[:, 2].mean().item(),
            "fixed_pair_repairs": int((was_wrong & now_right).sum()), "native_wrong_pairs": int(was_wrong.sum()),
            "fixed_pair_regressions": int((was_right & now_wrong).sum()), "native_right_pairs": int(was_right.sum()),
            "fixed_pair_ties": int((t[:, 2] == 0).sum()),
        }
    comparisons = {}
    for a, b in (("selective", "matched_permutation"), ("selective", "patch_delivery"), ("uniform", "permuted")):
        delta = tables[a][:, 0] - tables[b][:, 0]
        comparisons[a + "_minus_" + b] = {"delta_mAP_pp": delta.mean().item()*100, "ci_pp": paired_interval(delta, ql)}

    angular = (features["native"] * features["uniform"]).sum(-1).cpu()
    diagnostics = {}
    for role, take in (("sketch", slice(0,nq)), ("photo", slice(nq,None))):
        diagnostics[role] = {
            "mean_native_uniform_cosine": angular[take].mean().item(),
            "mean_patch_mass": fields["patch_mass"][take].mean().item(),
            "mean_normalized_patch_entropy": fields["patch_entropy"][take].mean().item(),
        }
    report = {
        "split": split, "queries": nq, "gallery": len(gl), "classes": len(class_names), "map_k": map_k,
        "p_k": p_k, "seed": 42, "rows_sha256": row_hash, "source_sha256": hashes, "locked_method": lock and lock["choice"],
        "metrics": summary, "comparisons": comparisons, "diagnostics": diagnostics, "max_angle_cosine_error": angle_error,
        "elapsed_s": time.monotonic()-start,
    }
    split_dir = out / split
    np.savez_compressed(split_dir / "queries.npz", class_id=ql.numpy(),
                        native_positive=torch.cat([pair[0] for pair in anchors]).flatten().cpu().numpy(),
                        native_negative=torch.cat([pair[1] for pair in anchors]).flatten().cpu().numpy(),
                        **{key: value.numpy() for key, value in tables.items()})
    write_json(split_dir / "summary.json", report)
    if split == "seen":
        choice = max(CANDIDATES, key=lambda name: summary[name]["mAP_pct"])
        record = {"choice": choice, "selection_split": "seen", "seen_rows_sha256": row_hash,
                  "source_sha256": hashes, "selection_mAP_pct": {k: summary[k]["mAP_pct"] for k in CANDIDATES}}
        path = out / "lock.json"
        if path.exists() and json.loads(path.read_text()) != record:
            raise ValueError("A different seen-only lock already exists.")
        write_json(path, record)
        print("LOCK", choice, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("splits", nargs="+", choices=SPLITS)
    args = parser.parse_args()
    for split in args.splits:
        evaluate(args.out, split)

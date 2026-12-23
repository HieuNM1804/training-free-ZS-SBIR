"""Change only the positive pair law, keeping every individual photo marginal fixed."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gain_budget import replay, sha
from geometry import p, read
from lexical_study import CHECKPOINT, SEED, SHARDS, setup
from semantic_measurement_budget import pair_contrast
from semantic_measurement_target import gallery_halves


def different_objects(a, b, groups):
    """Choose i uniformly, then j uniformly from its group with j != i."""
    n = len(groups)
    _, group = np.unique(groups, return_inverse=True)
    counts = np.bincount(group)
    if counts.min() < 2:
        raise ValueError("A group has no second reference object")
    group = torch.as_tensor(group, device=a.device)
    counts = torch.as_tensor(counts, device=a.device)
    membership = torch.nn.functional.one_hot(group, len(counts)).T.to(a)
    total_b = membership @ b
    partner_b = (total_b[group] - b) / (counts[group, None] - 1)
    joint = a.T @ partner_b / n
    if joint.min() < -1e-13 or not torch.allclose(joint.sum(0), b.mean(0), atol=1e-12, rtol=0):
        raise ValueError("Invalid distinct-object law")
    return joint.clamp_min(0)


def build_models(image, gi, meta, draw, photo, tau):
    folds = gallery_halves(gi)
    # This oracle/explanatory experiment excludes every source photograph of the test sketches.
    eligible = np.ones(len(gi), dtype=bool)
    eligible[meta["source_ids_in_gallery"].unique().numpy()] = False
    labels = meta["gallery_labels"].numpy()
    a_full = (tau * (image @ draw.T)).softmax(1).double()
    b_full = (tau * (image @ photo.T)).softmax(1)
    plans, summaries = [], []
    for held in (0, 1):
        ref = np.flatnonzero((folds != held) & eligible)
        cols = np.flatnonzero(folds == held)
        if np.intersect1d(cols, ref).size or not eligible[ref].all():
            raise ValueError("Reference overlaps a held gallery item or sketch source")
        a = a_full[ref]
        b = b_full[ref].double()
        a = a / a.sum(1, keepdim=True)
        b = b / b.sum(1, keepdim=True)
        group = labels[ref]
        generator = np.random.default_rng(np.random.SeedSequence([SEED, held]))
        same_image = a.T @ b / len(ref)
        other = different_objects(a, b, np.zeros(len(ref), dtype=np.int64))
        laws = {"same_image":same_image, "same_category":different_objects(a, b, group),
                "shuffled_category":different_objects(a, b, generator.permutation(group))}
        gal = b_full[cols].double().T.contiguous()
        ids = torch.as_tensor(cols, device=gal.device)
        local, record = {}, {}
        for name, law in laws.items():
            if not torch.allclose(law.sum(1), a.mean(0), atol=1e-12, rtol=0):
                raise ValueError("Source word marginals changed")
            record[name] = {"same_noun_mass":float(law.diagonal().sum())}
            for omit_same_name in (False, True):
                pos = law.clone()
                neg = other.clone()
                if omit_same_name:
                    pos.fill_diagonal_(0)
                    neg.fill_diagonal_(0)
                pos /= pos.sum()
                neg /= neg.sum()
                tag = name + ("_different_names" if omit_same_name else "_all_names")
                local[tag] = (pos @ gal, neg @ gal)
        plans.append((ids, local))
        summaries.append({"held":held, "reference_count":len(ref), "held_count":len(cols),
                          "reference_class_sizes":np.bincount(group).tolist(), "laws":record})
    return b_full, plans, summaries


@torch.inference_mode()
def run(split, part):
    setup()
    meta = torch.load(p / f"gain-budget-{split}.pt", map_location="cpu", weights_only=True)
    qi, gi = meta["query_ids"].numpy(), meta["gallery_ids"].numpy()
    truth, labels = meta["query_labels"], meta["gallery_labels"]
    _, rgb, _ = read("photo")
    _, sketch, flip = read("sketch")
    draw, photo = [torch.load(p / f"{n}.pt", weights_only=True).cuda() for n in ("drawing", "photo")]
    model = torch.jit.load(CHECKPOINT, map_location="cuda").eval()
    scale = float(model.logit_scale.exp())
    del model
    gallery, plans, summaries = build_models(rgb[gi], gi, meta, draw, photo, scale)
    queries = ((scale * (sketch[qi] @ draw.T)).softmax(1) + (scale * (flip[qi] @ draw.T)).softmax(1)) / 2
    k = 200 if split == "sketchy_2" else len(gi)
    level = torch.linspace(.75, -.75, k)
    features = torch.stack((level, (1 - level.square()).sqrt()), dim=1)
    unit = torch.tensor([[1., 0.]])
    mat = gallery.T.contiguous()
    blocks = np.array_split(np.arange((len(qi) + 191) // 192), SHARDS[split])[part]
    rows, indexes = {}, []
    for block in blocks:
        ids = np.arange(192 * block, min(192 * (block + 1), len(qi)))
        x = queries[ids]
        def record(name, scores):
            order = scores.topk(k, dim=1).indices
            vals = replay(order, truth[ids], labels, split, unit, features).numpy()
            rows.setdefault(name, []).append(vals)
            return vals
        base = record("semantic", x @ mat)
        if not np.array_equal(base, meta["original_KD"]["semantic"][ids].numpy()):
            raise ValueError("Mismatch with the original per-sketch KD baseline")
        for name in plans[0][1]:
            scores = torch.empty((len(ids),len(gi)), device=x.device, dtype=torch.float64)
            for col, section in plans:
                positive, null = section[name]
                den = x.double() @ null
                if den.min() <= 0:
                    raise ValueError("Zero probability under the null")
                scores[:,col] = (x.double() @ positive) / den
            record(name, scores)
        indexes.append(ids)
    out = p / f"object-pair-{split}-part{part}.npz"
    np.savez_compressed(out, query_ids=np.concatenate(indexes), code=np.array(sha(Path(__file__))),
                        **{k:np.concatenate(v) for k,v in rows.items()})
    if part == 0:
        (p / f"object-pair-{split}-references.json").write_text(json.dumps(summaries))
    print(json.dumps({"queries":sum(map(len,indexes)), "archive_sha256":sha(out)}), flush=True)


def merge(split):
    meta = torch.load(p / f"gain-budget-{split}.pt", map_location="cpu", weights_only=True)
    shards = [np.load(p / f"object-pair-{split}-part{j}.npz", allow_pickle=False) for j in range(SHARDS[split])]
    code = sha(Path(__file__))
    if any(s["code"].item() != code for s in shards):
        raise ValueError("Mismatched scorer revisions")
    data = {k:np.concatenate([s[k] for s in shards]) for k in shards[0].files if k != "code"}
    labels = meta["query_labels"].numpy()
    if not np.array_equal(data["query_ids"], np.arange(len(labels))):
        raise ValueError("Missing or duplicate test queries")
    metric = {k:(100*v.mean(0)).tolist() for k,v in data.items() if k != "query_ids"}
    pairs = {}
    for event in ("all_names", "different_names"):
        target = data["same_category_" + event]
        pairs[event] = {other:pair_contrast(target, data[other], labels) for other in
                        ("semantic", "same_image_" + event, "shuffled_category_" + event)}
    out = p / f"object-pair-{split}.npz"
    np.savez_compressed(out, labels=labels, **data)
    report = {"split":split, "seed":SEED, "queries":len(labels), "gallery":len(meta["gallery_ids"]),
              "source_photo_count_excluded_from_reference":len(meta["source_ids_in_gallery"].unique()),
              "metric_rows":metric, "class_oracle_contrasts":pairs,
              "references":json.loads((p / f"object-pair-{split}-references.json").read_bytes()),
              "archive_sha256":sha(out), "code_sha256":code, "kd_sha256":sha(p/"kd_eval.py")}
    (p / f"object-pair-{split}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(metric), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("split", choices=tuple(SHARDS))
    cli.add_argument("part", type=int)
    args = cli.parse_args()
    merge(args.split) if args.part == -1 else run(args.split, args.part)

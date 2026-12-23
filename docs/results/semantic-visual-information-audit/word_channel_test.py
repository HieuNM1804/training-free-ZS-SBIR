"""Test whether one class-independent corruption of public words is compatible with paired data."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from gain_budget import all_paths, sha, source_ids
from geometry import p, read


def risk_curve(a, b, prior):
    """Bayes error at arbitrary binary priors when the only observation is a sampled word."""
    ranks = np.argsort(b / (a + b), kind="stable")
    switch = b[ranks] / (a[ranks] + b[ranks])
    stopped = np.searchsorted(switch, prior, side="right")
    running_a = np.r_[0., np.cumsum(a[ranks])]
    running_b = np.r_[0., np.cumsum(b[ranks])]
    return prior * (running_a[-1] - running_a[stopped]) + (1 - prior) * running_b[stopped]


def evaluate_pair(select, validate, left, right):
    a, b = select[0, left], select[0, right]
    c, d = select[1, left], select[1, right]
    knots = np.unique(np.r_[0., .5, 1., b / (a + b), d / (c + d)])
    risk_gap = risk_curve(a, b, knots) - risk_curve(c, d, knots)
    idx = [int(np.argmin(risk_gap)), int(np.argmax(risk_gap))]
    records = []
    for origin, k in enumerate(idx):
        prior = knots[k]
        a0, a1 = select[origin, left], select[origin, right]
        # Fix a feasible decision using discovery subjects only.
        predict_left = prior * a0 >= (1 - prior) * a1
        b0, b1 = validate[origin, left], validate[origin, right]
        tested = prior * b0[~predict_left].sum() + (1-prior) * b1[predict_left].sum()
        a0, a1 = validate[1-origin, left], validate[1-origin, right]
        rival_optimum = np.minimum(prior * a0, (1-prior) * a1).sum()
        # A positive advantage beats even the optimum of the other *empirical* channel.
        records.append([float(prior), float(100 * abs(risk_gap[k])), float(100 * (rival_optimum-tested))])
    gap_equal = np.minimum(.5 * validate[0, left], .5 * validate[0, right]).sum()
    gap_equal -= np.minimum(.5 * validate[1, left], .5 * validate[1, right]).sum()
    return records, float(100 * gap_equal)


def examine(means, classes):
    rows = []
    for i, j in itertools.combinations(range(len(classes)), 2):
        first, eq_b = evaluate_pair(means[0], means[1], i, j)
        second, eq_a = evaluate_pair(means[1], means[0], i, j)
        rows.append({"classes": [classes[i], classes[j]], "discover_A_test_B": first,
                     "discover_B_test_A": second, "equal_prior_sketch_minus_photo_error": [eq_b, eq_a]})
    summary = {"class_pairs": len(rows), "directions": {}}
    for ix, key in enumerate(("sketch_beats_photo", "photo_beats_sketch")):
        def validation(z):
            return [z[t][ix][2] for t in ("discover_A_test_B", "discover_B_test_A")]
        winner = max(rows, key=lambda z: z["discover_A_test_B"][ix][1])
        minima = np.array([min(validation(row)) for row in rows])
        summary["directions"][key] = {"pairs_positive_both_folds": int((minima > 1e-8).sum()),
                                      "pairs_over_one_point_both": int((minima > 1).sum()),
                                      "largest_discovery_pair": winner["classes"],
                                      "discovery_prior_gap_heldout_advantage": winner["discover_A_test_B"][ix],
                                      "reverse_fold_same_pair": winner["discover_B_test_A"][ix]}
    eq = np.array([z["equal_prior_sketch_minus_photo_error"] for z in rows])
    summary["mean_equal_prior_sketch_minus_photo_error"] = float(eq.mean())
    return summary, rows


@torch.inference_mode()
def main(split):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    classes = json.loads((p / "classes.json").read_bytes())[split]
    yn, v, _ = read("photo")
    sn, x, flip = read("sketch")
    gi = [i for i, c in enumerate(yn) if c in classes]
    qi = [i for i, c in enumerate(sn) if c in classes]
    paths = all_paths("photo")
    photos = [paths[i] for i in gi]
    sketches = all_paths("sketch")
    own = source_ids(photos, [sketches[i] for i in qi])
    unique, inverse, count = own.unique(sorted=True, return_inverse=True, return_counts=True)
    cube = {}
    for name in ("drawing", "photo"):
        cube[name] = torch.load(p / f"{name}.pt", weights_only=True).cuda()
    model = torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt", map_location="cuda")
    tau = float(model.logit_scale.exp())
    del model
    def posterior(image, prompt):
        return (tau * (image @ cube[prompt].T)).softmax(1).cpu().double()
    rev = {name: posterior(x[qi], name) for name in cube}
    target = {name: posterior(v[[gi[j] for j in unique.tolist()]], name) for name in cube}
    indicators = np.array([classes.index(yn[gi[j]]) for j in unique.tolist()])
    if [classes[t] for t in indicators[inverse.numpy()]] != [sn[i] for i in qi]:
        raise ValueError("Source matching crossed classes")
    # The same physical sources appear on both sides, each with unit weight.
    split_ids = np.empty(len(unique), dtype=np.int64)
    for i in range(len(classes)):
        def order(j):
            path = Path(photos[unique[j].item()])
            return hashlib.sha256(f"42/{path.parent.name}/{path.stem}".encode()).digest()
        chosen = sorted(np.flatnonzero(indicators == i), key=order)
        split_ids[chosen[::2]], split_ids[chosen[1::2]] = 0, 1
    by_class = {name: [int(((indicators == i) & (split_ids == j)).sum()) for j in range(2)]
                for i, name in enumerate(classes)}
    if min(min(vv) for vv in by_class.values()) < 2:
        raise ValueError("A class has insufficient source objects")
    measured = {"published_templates": ((rev["drawing"] + posterior(flip[qi], "drawing")) / 2, target["photo"]),
                "shared_photo_single_view": (rev["photo"], target["photo"]),
                "shared_drawing_single_view": (rev["drawing"], target["drawing"])}
    out = {"split": split, "seed": 42, "source_objects": len(unique), "sketches": len(qi),
           "fold_source_counts": by_class, "code_sha256": sha(Path(__file__)), "summaries": {}}
    full = {"fold_source_ids_in_gallery": unique.tolist(), "folds": split_ids.tolist(), "pairs": {}}
    for name, (queries, paired_photos) in measured.items():
        drawing = torch.zeros((len(unique), queries.shape[1]),dtype=torch.float64)
        drawing.index_add_(0, inverse, queries)
        draws = (drawing / count[:, None]).numpy()
        # Each observed CLIP distribution describes a random public-word report.
        samples = np.stack((draws, paired_photos.numpy()))
        samples /= samples.sum(axis=-1, keepdims=True)
        if np.min(samples) <= 0 or not np.isfinite(samples).all():
            raise ValueError("Invalid word probabilities")
        means = np.array([[samples[:, (indicators == i) & (split_ids == j)].mean(1) for i in range(len(classes))]
                          for j in range(2)]).transpose(0, 2, 1, 3)
        summary, pairs = examine(means, classes)
        out["summaries"][name], full["pairs"][name] = summary, pairs
    raw = p / f"word-channel-pairs-{split}.json"
    raw.write_text(json.dumps(full, separators=(",", ":")) + "\n")
    out["all_pairs_sha256"] = sha(raw)
    (p / f"word-channel-{split}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["summaries"]["published_templates"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    main(parser.parse_args().split)

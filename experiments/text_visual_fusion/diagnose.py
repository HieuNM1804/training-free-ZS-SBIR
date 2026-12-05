"""Fixed-text, source-excluded diagnostic after the lock. No output feeds retrieval."""

import argparse
from pathlib import Path
import re

import numpy as np
import torch

from experiments.text_visual_fusion import encode, evaluate, protocol
from tf_sbir.text_visual_fusion import VIEWS


def bracket(reference, label, gallery_labels, source, max_gap=.005):
    positive = np.flatnonzero(gallery_labels == label)
    positive = positive[positive != source]
    neg = np.flatnonzero(gallery_labels != label)
    ordered = neg[np.argsort(reference[neg], kind="stable")]
    sorted_scores = reference[ordered]
    low = np.searchsorted(sorted_scores, reference[positive], side="left")-1
    high = np.searchsorted(sorted_scores, reference[positive], side="right")
    ok = (low >= 0) & (high < len(neg))
    pos, low, high = positive[ok], ordered[low[ok]], ordered[high[ok]]
    dl, dh = reference[pos]-reference[low], reference[high]-reference[pos]
    keep = (dl <= max_gap) & (dh <= max_gap)
    assert (dl > 0).all() and (dh > 0).all()
    return pos[keep], low[keep], high[keep], len(positive), (dl[keep]+dh[keep]).sum(dtype=np.float64)


@torch.inference_mode()
def run(out, split):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dest = out / "evaluation"
    lock = evaluate.read(dest / "lock.json")
    assert lock["sources"] == evaluate.implementation()
    q, g, labels, glabels, rows, _, _ = evaluate.load_split(out, split)
    features = evaluate.Embeddings(q, g, ["text"])
    labels, glabels = labels.numpy(), glabels.numpy()
    lookup = {(Path(n).parent.name, Path(n).stem): i for i, n in enumerate(rows["photo"])}
    sources = [lookup.get((Path(n).parent.name, re.sub(r"-[0-9]+$", "", Path(n).stem)), -1)
               if split.startswith("sketchy") else -1 for n in rows["sketch"]]
    views = list(VIEWS)
    terms = {"text": (features.text, g["native"])}
    terms.update({v: (q[VIEWS[v][0]], g[VIEWS[v][1]]) for v in views})
    fractions = np.full((len(labels), len(terms)), np.nan)
    sizes = np.zeros(len(labels), dtype=np.int64)
    eligible = 0
    total_gap = 0.
    for begin in range(0, len(labels), 32):
        slabs = {k: (x[begin:begin+32] @ y.T).cpu().numpy() for k, (x,y) in terms.items()}
        for j, text in enumerate(slabs["text"]):
            i = begin+j
            p, lo, hi, n, gap = bracket(text, labels[i], glabels, sources[i])
            sizes[i] = len(p)
            eligible += n
            total_gap += gap
            if not len(p):
                continue
            for column, scores in enumerate(slabs.values()):
                s = scores[j]
                lv, hv = s[p]-s[lo], s[p]-s[hi]
                wins = np.sum(lv > 0) + np.sum(hv > 0) + .5*(np.sum(lv == 0) + np.sum(hv == 0))
                fractions[i, column] = wins / (2*len(p))
    ok = sizes > 0
    assert ok.any() and np.all(fractions[ok, 0] == .5)
    results = {k: {"mean_query_win_pct":100*fractions[ok,j].mean(),
                   "excess_over_half_ci95_pp":evaluate.cluster_interval(fractions[ok,j]-.5, labels[ok])}
               for j, k in enumerate(terms)}
    npz = dest / f"{split}-matches.npz"
    np.savez_compressed(npz, fractions=fractions, sizes=sizes, class_id=labels, columns=list(terms))
    encode.write_json(dest / f"{split}-matches.json", {"split":split, "lock_sha256":encode.sha(dest/"lock.json"),
        "queries_eligible":len(ok), "queries_matched":int(ok.sum()), "matched_positives":int(sizes.sum()),
        "total_eligible_positives":eligible, "source_photos_removed":sum(i >= 0 for i in sources),
        "two_pairs_per_positive":True, "max_gap_allowed":.005, "mean_abs_gap":total_gap/(2*sizes.sum()),
        "metrics":results, "source_sha256":encode.sha(__file__), "per_query_sha256":encode.sha(npz)})
    print(split, results, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=protocol.SPLITS, required=True)
    args = p.parse_args()
    run(args.out, args.split)

"""Separate the direction and strength of seven public word contrasts using paired full-KD scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from gain_budget import replay, sha
from geometry import p, read
from semantic_measurement_budget import SEED, ContrastSpace, as_unit, pair_contrast


def sign(x):
    return torch.where(x >= 0, 1., -1.)


def realize(space, unit, original_length, margins, text, tau):
    coords = torch.linalg.solve_triangular(space.triangular.mT, margins, upper=False)
    length = coords.norm(dim=1, keepdim=True)
    feasible = length.flatten() <= 1. + 1e-10
    corrected = space.closest(unit, coords / length.clamp_min(1.))
    residual = (space.design.mT @ corrected.unsqueeze(-1) - margins).abs().amax((1, 2))
    if feasible.any() and residual[feasible].max().item() > 1e-8:
        raise ValueError("Requested margins were not realized")
    prob = (tau * ((corrected * original_length).float() @ text.T)).softmax(dim=1)
    return prob, (~feasible).cpu().numpy()


@torch.inference_mode()
def score(split, part):
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(1)
    meta = torch.load(p/f"gain-budget-{split}.pt", map_location="cpu", weights_only=True)
    parent_file = p/f"measurement-budget-{split}-part{part}.npz"
    parent = np.load(parent_file, allow_pickle=False)
    rows = parent["query_ids"]
    nominated_words = parent["word_ids"]
    peers = parent["photo_reference_ids"][:, 1]
    query_labels, gallery_labels = meta["query_labels"], meta["gallery_labels"]
    qi, gi = meta["query_ids"].tolist(), meta["gallery_ids"].tolist()
    _, all_sketches, flip = read("sketch")
    _, photos, _ = read("photo")
    source = all_sketches[qi]
    flip = flip[qi]
    photos = photos[gi]
    reference = normalize(photos.double(), dim=1)
    drawing, photo = [torch.load(p/f"{name}.pt", weights_only=True).cuda() for name in ("drawing", "photo")]
    model = torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt", map_location="cuda").eval()
    tau = float(model.logit_scale.exp())
    del model
    bank = (tau*(photos @ photo.T)).softmax(1).T.contiguous()
    cutoff = 200 if split == "sketchy_2" else len(gi)
    level = torch.linspace(.75, -.75, cutoff)
    features = torch.stack((level, (1-level.square()).sqrt()), 1)
    query_vector = torch.tensor([[1., 0.]])
    scores, failures = {}, {}
    agreement = []
    for offset in range(0, len(rows), 192):
        sl = slice(offset, offset+192)
        ids = rows[sl]
        peer = reference[peers[sl]]
        words = torch.as_tensor(nominated_words[sl], device="cuda")
        space = ContrastSpace(words, drawing, photo)
        true_margin = space.measurement @ peer.unsqueeze(-1)
        posteriors = {}
        flags = {}
        views = []
        for z in (source[ids], flip[ids]):
            unit, original_length = as_unit(z)
            raw = space.design.mT @ unit.unsqueeze(-1)
            native = space.measurement @ unit.unsqueeze(-1)
            views.append(torch.stack(((sign(raw)==sign(true_margin)).sum((1,2)),
                                      (sign(native)==sign(true_margin)).sum((1,2))), dim=1))
            for name, target in (("peer", true_margin), ("native", native)):
                for what, rhs in (("sign", sign(target)*raw.abs()),
                                  ("strength", sign(raw)*target.abs()),
                                  ("both", target)):
                    k = name + "_" + what
                    prob, bad = realize(space, unit, original_length, rhs, drawing, tau)
                    posteriors.setdefault(k, []).append(prob)
                    flags.setdefault(k, []).append(bad)
        agreement.append(torch.stack(views,dim=1).cpu().numpy())
        for k, (left, right) in posteriors.items():
            order = (((left + right)/2) @ bank).topk(cutoff, dim=1).indices
            kd = replay(order, query_labels[ids], gallery_labels, split, query_vector, features).numpy()
            scores.setdefault(k, []).append(kd)
            failures.setdefault(k, []).append(np.stack(flags[k], axis=1))
    out = {k:np.concatenate(v) for k,v in scores.items()}
    for actual, expected in (("peer_both","7_peer"),("native_both","7_same_sketch")):
        if not np.array_equal(out[actual], parent[expected]):
            raise ValueError(f"{actual} did not reproduce the original KD score for every sketch")
    dest = p/f"measurement-polarity-{split}-part{part}.npz"
    np.savez_compressed(dest, query_ids=rows, label=parent["labels"], semantic=parent["semantic"],
                        agreement=np.concatenate(agreement), **out,
                        **{"bad_"+k:np.concatenate(v) for k,v in failures.items()})
    print(json.dumps({"n":len(rows), "sha256":sha(dest)}), flush=True)


def merge(split):
    sources = [np.load(p/f"measurement-polarity-{split}-part{i}.npz", allow_pickle=False) for i in (0,1)]
    data = {k:np.concatenate([part[k] for part in sources]) for k in sources[0].files}
    base_report = json.loads((p/f"measurement-budget-{split}.json").read_bytes())
    if not np.array_equal(data["query_ids"], np.arange(base_report["queries"])):
        raise ValueError("The full unseen split was not scored")
    metrics, comparisons, attribution = {}, {}, {}
    names = ["semantic"] + [f"{origin}_{mode}" for origin in ("native","peer") for mode in ("sign","strength","both")]
    for k in names:
        metrics[k] = (100*data[k].mean(0)).tolist()
    for origin in ("native", "peer"):
        base, bit, mag, full = [data[k] for k in ("semantic",origin+"_sign",origin+"_strength",origin+"_both")]
        for k in ("sign","strength","both"):
            comparisons[origin+"_"+k] = pair_contrast(data[origin+"_"+k],base,data["label"])
        sign_effect = ((bit-base)+(full-mag))/2
        magnitude_effect = ((mag-base)+(full-bit))/2
        if not np.allclose(sign_effect+magnitude_effect, full-base, rtol=0, atol=1e-12):
            raise ValueError("The sign and strength attribution does not sum to the full change")
        attribution[origin] = {"sign":(100*sign_effect.mean(0)).tolist(), "strength":(100*magnitude_effect.mean(0)).tolist()}
    archive = p/f"measurement-polarity-{split}.npz"
    np.savez_compressed(archive,**data)
    report={"split":split, "seed":SEED, "queries":len(data["label"]), "gallery":base_report["gallery"],
            "metric_rows":metrics, "contrasts_vs_semantic":comparisons, "contributions":attribution,
            "percent_of_seven_signs_agreeing_with_label_oracle": (100*data["agreement"].mean((0,1))/7).tolist(),
            "agreement_order":["drawing","photo template on same sketch"], "infeasible_views":{k[4:]:int(x.sum()) for k,x in data.items() if k.startswith("bad_")},
            "code_sha256":sha(Path(__file__)), "kd_sha256":sha(p/"kd_eval.py"),
            "parent_code_sha256":sha(p/"semantic_measurement_budget.py"),
            "parent_archive_sha256":base_report["archive_sha256"], "archive_sha256":sha(archive)}
    (p/f"measurement-polarity-{split}.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(metrics),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    parser.add_argument("part",choices=("0","1","merge"))
    args=parser.parse_args()
    if args.part=="merge":
        merge(args.split)
    else:
        score(args.split,int(args.part))

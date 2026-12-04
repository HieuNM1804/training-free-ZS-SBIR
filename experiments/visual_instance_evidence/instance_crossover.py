"""Disentangle category and instance evidence at fixed text similarity."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import re
import sys

import numpy as np
import torch
from torch.nn.functional import normalize

HERE = Path(__file__).resolve().parent
PREVIOUS = Path("/kaggle/working/clip-rank/residual-lexical-expansion-v1")
sys.path.insert(0, str(PREVIOUS))
from evaluate import reference, save_tensor, sha
from donors import ordered_paths, hash_value
from expansion import frame
from matched_scores import contrast, matched_triplets
from public_tasks import source_geometry


def same_class_permutation(labels, keys):
    out = np.full(len(labels), -1)
    for category in np.unique(labels):
        ids = np.flatnonzero(labels == category)
        if len(ids) > 1:
            ids = sorted(ids, key=lambda i: hash_value("cycle:" + keys[i]))
            out[ids] = np.roll(ids, 1)
    assert set(out[out >= 0]) == set(np.flatnonzero(out >= 0))
    return out


def source_key(name):
    path = Path(name)
    return path.parent.name, re.sub(r"-[0-9]+$", "", path.stem)


def relative(scores, matched):
    pos, neg, above = matched
    if not len(pos):
        return np.full(len(scores), np.nan)
    return contrast(scores, (pos, neg, above))[0]


def interval(x, labels):
    classes = np.unique(labels)
    totals = np.array([x[labels == c].sum() for c in classes])
    sizes = np.array([(labels == c).sum() for c in classes])
    pick = np.random.default_rng(671).integers(len(classes), size=(5000, len(classes)))
    draws = totals[pick].sum(1) / sizes[pick].sum(1)
    return dict(queries=len(x), classes=len(classes), query_mean=float(x.mean()),
                class_macro=float((totals / sizes).mean()), class_CI95=np.quantile(draws, [.025,.975]).tolist())


def summarize(rows, names, labels):
    result = {}
    for i, n in enumerate(names):
        good = np.isfinite(rows[:, i])
        if good.any():
            result[n] = interval(rows[good, i], labels[good])
    differences = {}
    for a, b in (("original","other_same_class"), ("other_same_class","wrong_matched_text"),
                 ("original","wrong_matched_text"), ("original","wrong_random"), ("sibling","other_same_class")):
        if a not in names or b not in names:
            continue
        x = rows[:, names.index(a)] - rows[:, names.index(b)]
        good = np.isfinite(x)
        if good.any():
            differences[a + "_minus_" + b] = interval(x[good], labels[good])
    return dict(conditions=result, paired_differences=differences)


def assignment(deltas, categories):
    result = {}
    for subset, mask in (("all", np.ones(len(categories),dtype=bool)), ("text_failed_or_tied", deltas["text"] <= 0)):
        if not mask.any():
            continue
        result[subset] = {name: interval((np.sign(diff[mask])+1)/2, categories[mask]) for name, diff in deltas.items()}
    return result


def all_copy_rows(gallery):
    vectors = gallery.cpu().contiguous().numpy()
    copies = {}
    for i,row in enumerate(vectors):
        copies.setdefault(row.tobytes(), []).append(i)
    return [copies[row.tobytes()] for row in vectors]


@torch.inference_mode()
def run(split, base):
    before = json.loads((PREVIOUS / (split + ".json")).read_text())
    oldfile = PREVIOUS / (split + "-evidence.pt")
    assert sha(oldfile) == before["evidence_sha256"]
    old = torch.load(oldfile, weights_only=True, map_location="cpu")["diagnostic"]
    indices = old["indices"].numpy()
    raw, gallery, y, gy, coverage = reference.load_split(split)
    assert coverage == before["coverage"] and len(indices) == 512
    categories = y.numpy()[indices]
    target = gy.numpy()
    path = ordered_paths(split, "sketch", coverage)
    keys = [path[j] for j in indices]
    classes = same_class_permutation(categories, keys)
    text = reference.query(base, raw[indices], k=8, beta=30.)
    affinity = (normalize(text.double()) @ normalize(text.double()).T).cpu().numpy()
    wrong_match = np.empty(len(indices),dtype=np.int64)
    wrong_random = np.empty_like(wrong_match)
    distance_gap = np.full(len(indices),np.nan)
    paired = "paired" in old["donors"]
    donors = {"original": indices.copy(), "other_same_class": np.full_like(indices,-1),
              "wrong_matched_text": np.full_like(indices,-1), "wrong_random": np.full_like(indices,-1)}
    if paired:
        photo_ids = old["donors"]["paired"].numpy()
        photos = ordered_paths(split, "photo", coverage)
        siblings = {}
        for i,n in enumerate(path):
            siblings.setdefault(source_key(n), []).append(i)
        donors["sibling"] = np.full_like(indices,-1)
    for i, (k, same) in enumerate(zip(keys,classes)):
        assert same != i
        wrong = np.flatnonzero(categories != categories[i])
        wrong_random[i] = wrong[hash_value("instance-crossover:" + k) % len(wrong)]
        donors["wrong_random"][i] = indices[wrong_random[i]]
        if same >= 0:
            wrong_match[i] = wrong[np.argmin(abs(affinity[i,wrong] - affinity[i,same]))]
            distance_gap[i] = abs(affinity[i,wrong_match[i]] - affinity[i,same])
            donors["other_same_class"][i] = indices[same]
            donors["wrong_matched_text"][i] = indices[wrong_match[i]]
        else:
            wrong_match[i] = -1
        if paired:
            photo = Path(photos[photo_ids[i]])
            assert source_key(k) == (photo.parent.name, photo.stem)
            choices = [j for j in siblings[source_key(k)] if j != indices[i]]
            if choices:
                donors["sibling"][i] = choices[hash_value("sibling:" + k) % len(choices)]
    native = normalize(raw.double())
    images = normalize(gallery.double())
    names = ["text", *donors]
    arrays = {key: np.full((len(indices), len(names)),np.nan) for key in ("gallery", "precision_cutoff")}
    counts = {key: np.zeros(len(indices),dtype="int64") for key in arrays}
    copies = all_copy_rows(gallery) if paired else None
    text_scores = (text @ gallery.T).double()
    candidates = torch.stack([native[ids.clip(0)] for ids in donors.values()],dim=1)
    size = len(gallery)
    unit = source_geometry(raw[indices], base)
    _, _, bases, _, residual = frame(unit, base.atoms)
    if paired:
        donor_rgb = source_geometry(gallery[photo_ids],base)
        observed = {"text": [], "native": [], "residual": []}
        pair_indices = []
    for i,same in enumerate(classes):
        scores = torch.cat((text_scores[i:i+1], candidates[i] @ images.T)).cpu().numpy()
        omit = set(old["excluded_gallery_rows"][i].tolist())
        if paired:
            for j in (same, wrong_random[i], wrong_match[i]):
                if j >= 0:
                    omit.update(copies[photo_ids[j]])
        keep = np.ones(size,dtype=bool)
        keep[list(omit)] = False
        included = np.flatnonzero(keep)
        cutoff = included[np.argsort(-scores[0,included],kind="stable")[:before["p_k"]]]
        relevant = target == categories[i]
        for scope, subset in (("gallery",included),("precision_cutoff",cutoff)):
            triple = matched_triplets(scores[0], relevant, subset)
            counts[scope][i] = len(triple[0])
            values = relative(scores,triple)
            for j,idx in enumerate(donors.values(),start=1):
                if idx[i] < 0:
                    values[j] = np.nan
            arrays[scope][i] = values
        if paired and same >= 0:
            assert photo_ids[i] != photo_ids[same] and categories[i] == categories[same]
            places = [i,same]
            mids = [photo_ids[j] for j in places]
            pair_indices.append(i)
            matrices = {"text": text_scores[places][:,mids], "native": native[indices[places]] @ images[mids].T}
            z = donor_rgb[places]
            dot = (residual[places] / residual[places].norm(dim=1,keepdim=True)) @ z.T
            length = (1 - (z[None] @ bases[places]).square().sum(-1)).clamp_min(0).sqrt()
            assert length.min() > 1e-8
            matrices["residual"] = dot / length
            for n, mat in matrices.items():
                observed[n].append(float(mat[0,0] + mat[1,1] - mat[0,1] - mat[1,0]))
    summaries = {n:summarize(values,names,categories) for n,values in arrays.items()}
    result = dict(split=split, diagnostic_only=True, eligible_for_method_table=False, queries=len(indices), conditions=names,
                  source_evidence_sha256=sha(oldfile), category_controls=summaries, positives={k:int(v.sum()) for k,v in counts.items()},
                  matched_text_absolute_gap=dict(mean=float(np.nanmean(distance_gap)),median=float(np.nanmedian(distance_gap)),
                      maximum=float(np.nanmax(distance_gap)), within_001=float(np.mean(distance_gap[np.isfinite(distance_gap)]<=.01))),
                  unique_donors={k:int(len(np.unique(ids[ids>=0]))) for k,ids in donors.items()})
    evidence = dict(indices=torch.from_numpy(indices), labels=torch.from_numpy(categories.copy()), donors={k:torch.from_numpy(v) for k,v in donors.items()},
                    gaps=torch.from_numpy(distance_gap), category={k:torch.from_numpy(v) for k,v in arrays.items()},
                    counts={k:torch.from_numpy(v) for k,v in counts.items()})
    if paired:
        rows = np.array(pair_indices,dtype="int64")
        obs = {n: np.array(v) for n,v in observed.items()}
        result["same_class_instance_assignment"] = assignment(obs, categories[rows])
        evidence["assignment"] = dict(rows=torch.from_numpy(rows), partners=torch.from_numpy(classes[rows]),
                                      photo_ids=torch.from_numpy(photo_ids), deltas={n:torch.from_numpy(v) for n,v in obs.items()})
    name = HERE / (split + "-evidence.pt")
    save_tensor(evidence, name)
    result["evidence_sha256"] = sha(name)
    report = HERE / (split + ".json")
    partial = report.with_suffix(".partial")
    partial.write_text(json.dumps(result,indent=2,allow_nan=False))
    partial.replace(report)
    print(split,{k:round(v["query_mean"],5) for k,v in summaries["gallery"]["conditions"].items()},
          {k:round(v["query_mean"],5) for k,v in result.get("same_class_instance_assignment",{}).get("all",{}).items()},flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits",nargs="+",choices=("sketchy_1","sketchy_2","tuberlin"))
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = json.loads((reference.B / "config.json").read_text())
    assert all(sha(reference.B / n) == h for n,h in config["assets"].items())
    base = SimpleNamespace(**{n:t.double() for n,t in torch.load(reference.B/"constants.pt",map_location="cuda",weights_only=True).items() if not n.startswith("rotation_")})
    for name in parser.parse_args().splits:
        assert not (HERE / (name + ".json")).exists()
        run(name, base)

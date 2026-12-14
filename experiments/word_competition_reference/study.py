"""Predict fragile words using only each sketch and the 4,096 fixed seen photos."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from experiments.paired_domain_geometry import reference, probe
from experiments.patch_relation_geometry import cross
from tf_sbir import word_competition_reference as model
from tf_sbir.local_agreement_retrieval import LocalAgreementRetrieval
from tf_sbir import reflected_retrieval, local_agreement_retrieval
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches

data, common = cross.data, cross.common
BRANCH = "research/word-competition-reference"
PLAN = ("Pilot. Require local mean AP above original and controls and no more misses "
        "on either Sketchy split. No selection of word count, strength or temperature.")


def sources():
    return {**cross.sources(), **reference.sources(), **probe.sources(),
            **common.sources(Path(__file__), Path(model.__file__), Path(reflected_retrieval.__file__),
                             Path(local_agreement_retrieval.__file__))}


def anchors():
    bank, digest = common.capture.reference()
    rows = data.evaluate.read(reference.CACHE / "seen/rows.json")
    paths = [p for p in rows if p.split("/")[1] == "photo"]
    assert data.encode.rows_digest(rows) == reference.bank.SEEN
    assert len(paths) == 4096 and [reference.bank.row_id(p) for p in paths] == bank["ids"]
    ck = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    encoder = LocalAgreementRetrieval(ck, data.base.REF / "anchors.pt")
    mu = torch.tensor(CLIP_MEAN, device="cuda")[:, None, None]
    sd = torch.tensor(CLIP_STD, device="cuda")[:, None, None]
    rows = data.encode.Pixels(reference.CACHE / "pixels", paths)
    fields = defaultdict(list)
    for b in threaded_batches(rows, 48, 2, True):
        raw = b.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous().float() / 255
        for k, v in encoder.encode((raw - mu) / sd, "photo").items():
            fields[k].append(v)
    out = {k: torch.cat(v) for k, v in fields.items()}
    u, v = [bank[k].cuda() for k in ("native", "patch")]
    d = encoder.nouns.read(u, v, "photo", 601, 10)
    error = float((out["visual"] - d["v"]).abs().max())
    assert error < 1e-4 and len(out["lexical"]) == 4096
    return dict(u=u, v=out["visual"], h=out["point"], raw=d["p"], lex=out["lexical"],
                ct=out["covariance"], det=out["logdet"]), digest, error


def fixed_geometry(name, q, a, cov, idx):
    if name == "plain":
        return q["text"][idx] @ a["u"].T
    divergence = common.gaussian.divergence(cov[1][idx], cov[2][idx], a["ct"], a["det"])
    return ((q["t"][idx] @ a["h"].T + q["v"][idx] @ a["v"].T) / 2) * (-divergence).exp()


def gallery_geometry(name, q, g, cov, idx):
    if name == "plain":
        return q["text"][idx] @ g["u"].T
    t, v, _, like = common.similarities(q, g, cov, idx)
    return ((t + v) / 2) * like


def predict(p, ref_words, geom, shuffle=True):
    # A fixed permutation breaks association between geometry and word scores.
    perm = torch.randperm(len(ref_words), generator=torch.Generator().manual_seed(42)).cuda()
    hist, pairs = defaultdict(list), defaultdict(list)
    start = monotonic()
    for i in range(0, len(p), 16):
        sl = slice(i, i+16)
        x, d = p[sl], geom[sl]
        risks, counts = model.exposure(x, ref_words, d)
        if shuffle:
            risks["shuffled"] = model.exposure(x, ref_words, d[:, perm])[0]["pivotal"]
        risks["prior"] = x.double() / x.double().sum(1, keepdim=True)
        for key, val in counts.items():
            pairs[key].append(val)
        for key, val in risks.items():
            hist[key].append(val)
        if (i + 16) % 256 == 0 or i + 16 >= len(p):
            print("processed", min(i+16, len(p)), round(monotonic()-start, 2), flush=True)
    return ({k: torch.cat(v) for k, v in hist.items()}, {k: torch.cat(v) for k, v in pairs.items()})


def retrospect(split, ids, predictions, arrays, results, digest):
    file = data.ROOT.parent / "single-word-fragility" / "results" / f"deletions-{split}.npz"
    info = data.evaluate.read(file.with_suffix(".json"))
    assert data.encode.sha(file) == info["npz_sha256"] and info["bank"] == digest
    k = info["k"]
    with np.load(file) as old:
        np.testing.assert_array_equal(arrays["class_id"], old["class_id"][ids])
        np.testing.assert_array_equal(arrays["source_id"], old["source_id"][ids])
        for name, risks in predictions.items():
            hit = np.unpackbits(old[name+"_bits"][ids], axis=1, count=601).astype(bool)
            pre = old[name+"_counts"][ids, 0] < k
            arrays[name+"_hit"] = pre
            for key, v in risks.items():
                r = v.cpu().numpy()
                mass = r.sum(1)
                choice = r.argmax(1)
                decision = hit[np.arange(len(ids)), choice]
                # Account for the choice to leave all words intact.
                change = (r * (hit.astype(float) - pre[:, None])).sum(1)
                tag = name + "_" + key
                arrays[tag+"_word"] = np.where(mass > 0, choice, -1).astype(np.int16)
                arrays[tag+"_diag"] = np.stack((mass, r.max(1), change), 1)
                results[tag].update(soft=[float(change[~pre].sum()), float(-change[pre].sum())],
                    hard=[int((~pre & decision & (mass > 0)).sum()), int((pre & ~decision & (mass > 0)).sum())])
                print(tag, results[tag], flush=True)
    return info["npz_sha256"]


@torch.inference_mode()
def run(split, commit):
    data.setup()
    a, digest, err_ref = anchors()
    print("anchors ready", digest, err_ref, flush=True)
    q, g, cov, src, ql, gl, paths, classes, coverage, idx, meta, err, replay = cross.inputs(split)
    assert digest == meta["bank_sha256"]
    ids = probe.pilot(paths["sketch"])
    arrays = dict(query_index=idx[ids], class_id=ql[ids].numpy(), source_id=src.cpu().numpy()[ids])
    words = data.word_banks()
    raw = (100 * (q["u"] @ words["source"].T)).softmax(1)
    photos = (100 * (g["u"] @ words["target"].T)).softmax(1)
    results, predictions = {}, {}
    for name, p, y, ref in (("plain", raw[ids], photos, a["raw"]), ("local", q["lex"][ids], g["lex"], a["lex"])):
        geom = fixed_geometry(name, q, a, cov, ids)
        risks, counts = predict(p, ref, geom)
        predictions[name] = risks
        for key, count in counts.items():
            arrays[name+"_pairs_"+key] = count.cpu().numpy()
        geom = gallery_geometry(name, q, g, cov, ids)
        candidates = {"original": p, **{k: model.expectation(p, v) for k, v in risks.items()}}
        for key, x in candidates.items():
            tag = name + "_" + key
            rows = []
            for i in range(0, len(ids), 64):
                sl = slice(i, i+64)
                score = (x[sl] @ y.T) * geom[sl]
                rows.append(data.metric(score, ql[ids[sl]], gl, split, canonical=i == 0))
            vals = arrays[tag] = torch.cat(rows).numpy()
            results[tag] = dict(ap_p=(100 * vals.mean(0, dtype=float)).tolist(), misses=int((vals[:, 1] == 0).sum()))
            print(tag, results[tag], flush=True)
    check = retrospect(split, ids, predictions, arrays, results, digest)
    f = data.OUT / f"competition-{split}.npz"
    np.savez_compressed(f, **arrays)
    data.encode.write_json(f.with_suffix(".json"), dict(
        split=split, classes=classes, queries=len(ql), photos=len(gl), coverage=coverage, pilot=len(ids),
        seed=42, branch=BRANCH, commit=commit, device=torch.cuda.get_device_name(), b1_error=err,
        bank=digest, anchors=4096, reference_error=err_ref, replay=replay, sources=sources(),
        results=results, decision=PLAN, diagnostic=check, npz_sha256=data.encode.sha(f)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split, args.commit)

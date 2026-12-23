"""Test whether a covariance that generalizes across redraws also generalizes from sketch to photo."""

import argparse
from collections import defaultdict
from pathlib import Path
import re
import time

import numpy as np
import torch

from experiments.depiction_cross_moments import capture
from experiments.query_cue_dependence import study as base
from experiments.text_visual_fusion import encode, evaluate
from tf_sbir import depiction_cross_moments as method


ROOT = capture.ROOT
OUT = ROOT / "results"
SPLITS = ("sketchy_1", "sketchy_2")
MODES = ("cross", "moment", "correlation", "aug_cross")
DIMS = (16, 32, 64)
SCALES = ("mean", "location")


def sources():
    files = (Path(__file__), Path(capture.__file__), Path(capture.old.__file__),
             Path(capture.old.method.__file__), Path(method.__file__))
    return {**base.sources(), **{p.relative_to(ROOT).as_posix(): encode.sha(p) for p in files}}


def read(paths, d, scale, names, through, bank):
    output = {}
    positions = {p: j for j, p in enumerate(paths)}
    assert len(positions) == len(paths)
    filled = set()
    signature = capture.signature()
    for n in range(through):
        names0 = evaluate.read(base.CACHE / f"chunk-{n:04}.json")
        if not any(p in positions for p in names0):
            continue
        f = capture.DEST / f"{n:04}.pt"
        end = time.monotonic() + 1200
        while not f.exists() and time.monotonic() < end:
            time.sleep(1)
        pack = torch.load(f, mmap=True, weights_only=True)
        rows = [names0[k] for k in pack["positions"]]
        assert tuple(pack["signature"]) == (encode.rows_digest(rows), signature, bank)
        pairs = [(k, positions[p]) for k, p in enumerate(rows) if p in positions]
        for j in range(0, len(pairs), 64):
            src, dst = map(list, zip(*pairs[j:j + 64]))
            assert filled.isdisjoint(dst)
            filled.update(dst)
            vals = {k: a[src].cuda().float() for k, a in pack["fields"].items() if k.startswith((scale + "_", "mean_u", "mean_v"))}
            desc = method.descriptors(vals, d, scale)
            mean_length = (vals["mean_u"][:, :d].norm(dim=1) * vals["mean_v"][:, :d].norm(dim=1)).clamp_min(1e-8)
            for k, src_name in (("length", "cross"), ("wrong_length", "shuffled")):
                desc[k] = vals[scale + "_" + src_name][:, :d, :d].flatten(1).norm(dim=1, keepdim=True) / mean_length[:, None]
            for name in names:
                a = desc[name]
                if name not in output:
                    output[name] = torch.empty((len(paths), *a.shape[1:]), dtype=a.dtype, device=a.device)
                output[name][dst] = a
    assert len(filled) == len(paths)
    return output


def spatial_gate(paths, through):
    pos = {p: i for i, p in enumerate(paths)}
    assert len(pos) == len(paths)
    probs = torch.empty((len(paths), 601), device="cuda")
    filled = set()
    for n in range(through):
        rows = evaluate.read(base.CACHE / f"chunk-{n:04}.json")
        pairs = [(i, pos[p]) for i, p in enumerate(rows) if p in pos]
        if pairs:
            pack = torch.load(capture.EXACT / f"{n:04}.pt", mmap=True, weights_only=True)
            assert tuple(pack["signature"]) == (encode.rows_digest(rows), capture.old.signature())
            src, dst = map(list, zip(*pairs))
            assert filled.isdisjoint(dst)
            filled.update(dst)
            probs[dst] = pack["fields"]["value_control_mix"][src].cuda()
    assert len(filled) == len(paths)
    return probs


def select():
    inputs = [OUT / f"pilot-{s}.json" for s in SPLITS]
    runs = [evaluate.read(f) for f in inputs]
    assert all(r["sources"] == sources() for r in runs)
    means = {n: np.mean([r["scores"][n] for r in runs], axis=0).tolist()
             for n in runs[0]["scores"] if n.endswith("/half") and n.startswith("d")}
    chosen = max(means, key=lambda n: tuple(means[n]))
    encode.write_json(OUT / "shortlist.json", {"sources": sources(), "primary": chosen, "means": means,
                      "pilot_sha256": [encode.sha(f) for f in inputs]})
    print(chosen, flush=True)


@torch.inference_mode()
def run(split, phase):
    started = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUT.mkdir(exist_ok=True)
    primary = None
    plans = [(d, scale) for d in DIMS for scale in SCALES]
    if phase == "full":
        lock = evaluate.read(OUT / "shortlist.json")
        assert lock["sources"] == sources()
        primary = lock["primary"]
        rank, scale, winning_mode, _ = primary.split("/")
        plans = [(int(rank[1:]), scale)]
    q, g, ql, gl, paths, classes, coverage, idx, meta, err = base.prepare(split, phase, 601, 10)
    qpaths = [paths["sketch"][i] for i in idx]
    through = evaluate.read(base.CACHE / split / "ready.json")["through_chunk"]
    post = spatial_gate(qpaths, through)
    rows = qpaths + paths["photo"]
    mk, pk = (200, 200) if split == "sketchy_2" else (0, 100)
    results = defaultdict(list)
    diag = defaultdict(list)
    gallery_source = defaultdict(list)
    for j, p in enumerate(paths["photo"]):
        file = Path(p)
        gallery_source[(file.parent.name, file.stem)].append(j)
    source_rows = [gallery_source[(Path(p).parent.name, re.sub(r"-[0-9]+$", "", Path(p).stem))] for p in qpaths]
    for d, scale in plans:
        names = {"cross", "moment", "correlation", "length"}
        if phase == "full":
            names.update(("first", "uu", "vv", "shuffled_cross", "shuffled_moment", "shuffled_correlation", "wrong_length"))
        desc = read(rows, d, scale, names, through, meta["bank_sha256"])
        nq = len(ql)
        query = {k: a[:nq] for k, a in desc.items()}
        gallery = {k: a[nq:] for k, a in desc.items()}
        prefix = f"d{d}/{scale}/"
        for i in range(0, nq, 64):
            sl = slice(i, i + 64)
            word = post[sl] @ g["p"].T
            text = q["b1_dual"][sl] @ g["h"].T
            original = q["v"][sl] @ g["v"].T
            def keep(tag, score):
                x = score.cpu()
                vals = evaluate.batched_metrics(x, ql[sl], gl, mk, pk)
                if i % 2048 == 0 or (tag == primary and phase == "full"):
                    actual = evaluate.evaluate_batch(list(zip(x, ql[sl], strict=True)), gl, mk, pk)
                    assert (vals - actual).abs().max() < 1e-6
                results[tag].append(vals)
            def augment(cross, nqnorm, ngnorm):
                return (original + nqnorm * ngnorm.T * cross) / ((1 + nqnorm.square()).sqrt() * (1 + ngnorm.square()).sqrt().T)
            values = {k: query[k][sl] @ gallery[k].T for k in ("cross", "moment", "correlation")}
            values["aug_cross"] = augment(values["cross"], query["length"][sl], gallery["length"])
            if phase == "full":
                for k in ("first", "uu", "vv"):
                    values[k] = query[k][sl] @ gallery[k].T
                for mode in ("cross", "moment", "correlation"):
                    values["wrong_photo_" + mode] = query[mode][sl] @ gallery["shuffled_" + mode].T
                values["wrong_photo_aug_cross"] = augment(values["wrong_photo_cross"], query["length"][sl], gallery["wrong_length"])
                # Evaluation-only membership masks for pairwise scores already computed above.
                correct = ql[sl, None].cuda() == gl[None, :].cuda()
                matched = torch.zeros_like(correct)
                pairs = [(a, j) for a, refs in enumerate(source_rows[i:i + 64]) for j in refs]
                if pairs:
                    a, j = zip(*pairs)
                    matched[list(a), list(j)] = True
                masks = torch.stack((matched, correct & ~matched, ~correct)).float()
                counts = masks.sum(2)
            if (d, scale) == plans[0]:
                keep("original/half", word * .5 * (text + original))
                if phase == "full":
                    keep("original/image", original)
                    keep("original/visual", word * original)
                    keep("word", word)
            for name, cos in values.items():
                assert cos.abs().max() < 1.0001
                tag = prefix + name
                keep(tag + "/half", word * .5 * (text + cos))
                if phase == "full" and name in MODES:
                    keep(tag + "/image", cos)
                    keep(tag + "/visual", word * cos)
                if phase == "full":
                    stats = (masks * cos).sum(2) / counts
                    diag[name].append(stats.T.cpu())
        del query, gallery, desc
        print(split, phase, d, scale, round(time.monotonic() - started, 1), flush=True)
    arr = {n: torch.cat(v).numpy() for n, v in results.items()}
    ds = {n: torch.cat(v).numpy() for n, v in diag.items()}
    f = OUT / f"{phase}-{split}.npz"
    np.savez_compressed(f, **arr, **{"gallery_contrast/" + n: v for n, v in ds.items()}, class_id=ql.numpy(), query_index=idx)
    vals = {n: (100 * a.mean(0, dtype=np.float64)).tolist() for n, a in arr.items()}
    ci = {}
    if primary:
        for ctrl in ("original/half", prefix + "wrong_photo_" + winning_mode + "/half", prefix + "first/half"):
            ci[ctrl] = base.ci(arr[primary][:, 0], arr[ctrl][:, 0], ql.numpy())
    encode.write_json(f.with_suffix(".json"), {"phase": phase, "split": split, "sources": sources(), "scores": vals,
              "queries": len(ql), "photos": len(gl), "classes": classes, "coverage": coverage, "bank": meta["bank_sha256"],
              "seed": 42, "anchors": 4096, "b1_replay_error": err, "primary": primary, "paired_95ci": ci,
              "gallery_columns": ["exact_source", "other_photo_same_class", "photo_other_class"],
              "gallery_contrasts": {n: np.nanmean(v, axis=0, dtype=np.float64).tolist() for n, v in ds.items()},
              "hardware": torch.cuda.get_device_name(), "seconds": time.monotonic() - started, "npz_sha256": encode.sha(f)})
    print(split, sorted([(round(v[0], 4), n) for n, v in vals.items()], reverse=True)[:8], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shortlist", action="store_true")
    p.add_argument("--split", choices=SPLITS)
    p.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    args = p.parse_args()
    if args.shortlist:
        select()
    else:
        run(args.split, args.phase)

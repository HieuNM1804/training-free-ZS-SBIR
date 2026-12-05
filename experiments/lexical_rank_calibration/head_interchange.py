"""Change attention, patch values, and headwise value directions separately inside the measured patch message."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.lexical_rank_calibration import block_interchange as block, common as data
from experiments.query_cue_dependence import crossover
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches
from tf_sbir.single_noun import geometry
from tf_sbir.text_visual_fusion import VisualReadouts


def read_heads(reader, pixels):
    v = reader.visual
    grid = v.conv1(pixels).flatten(2).transpose(1, 2)
    x = torch.cat((v.class_embedding.expand(len(grid), 1, -1), grid), 1)
    x = v.ln_pre(x + v.positional_embedding).transpose(0, 1)
    for layer in reader.blocks[:-1]:
        x = layer(x)
    last = reader.blocks[-1]
    t = last.ln_1(x).transpose(0, 1)
    att = last.attn
    qw, kw, vw = att.in_proj_weight.chunk(3)
    qb, kb, vb = att.in_proj_bias.chunk(3)
    q = F.linear(t[:, :1], qw, qb).reshape(len(x[0]), 12, 1, 64)
    k = F.linear(t, kw, kb).reshape(len(t), 50, 12, 64).transpose(1, 2)
    av = ((q @ k.transpose(2, 3)) / 8).softmax(3)[:, :, 0]
    value = F.linear(t, vw).reshape(len(t), 50, 12, 64).transpose(1, 2)
    carrier = x[0] + att.out_proj((av[:, :, :1] * value[:, :, 0]).flatten(1) + vb)
    return carrier, av[:, :, 1:], value[:, :, 1:]


def pooled(a, v):
    return (a[:, :, None, :] @ v)[:, :, 0]


def capture(reader, paths, rich):
    rows = data.encode.Pixels(data.base.CACHE / "pixels", paths)
    mu = torch.tensor(CLIP_MEAN, device="cuda").view(1, 3, 1, 1)
    sd = torch.tensor(CLIP_STD, device="cuda").view(1, 3, 1, 1)
    out = defaultdict(list)
    for raw in threaded_batches(rows, 48, 2, True):
        x = raw.cuda(non_blocking=True).float().permute(0, 3, 1, 2).contiguous() / 255
        c, a, v = read_heads(reader, (x - mu) / sd)
        out["a"].append(a.cpu())
        out["length"].append(pooled(a, v).norm(dim=2).cpu())
        if rich:
            out["v"].append(v.cpu())
            out["c"].append(c.cpu())
    return {n: torch.cat(chunks) for n, chunks in out.items()}


def states(a, v, other_a, other_v, length):
    qm, pm = a.sum(2, keepdim=True), other_a.sum(2, keepdim=True)
    qloc, ploc = a / qm.clamp_min(1e-20), other_a / pm.clamp_min(1e-20)
    qread = pooled(a, v)
    yield "head_mass", pooled(pm * qloc, v)
    yield "position", pooled(qm * ploc, v)
    yield "attention", pooled(other_a, v)
    yield "position_shifted", pooled(qm * ploc.roll(17, 2), v)
    yield "head_length", F.normalize(qread, dim=2) * length[:, :, None]
    if other_v is not None:
        pread = pooled(other_a, other_v)
        yield "values", pooled(a, other_v)
        yield "head_direction", F.normalize(pread, dim=2) * qread.norm(dim=2, keepdim=True)
        yield "entire_message", pread


@torch.inference_mode()
def run(split):
    data.setup()
    start = time.monotonic()
    q, g, qp, ql, gl, paths, classes, cov, idx, meta, err, _ = data.prepare(split, "pilot")
    qpaths = [paths["sketch"][j] for j in idx]
    words = data.word_banks()["source"]
    reference, ids, _ = data.source_photos(paths, g["p"])
    reference = reference[idx]
    labels = np.unique([p.split("/")[2] for p in paths["sketch"]], return_inverse=True)[1]
    perms, _ = crossover.make_assignments(paths["sketch"], labels, 0)
    donors = {"source": ids[idx, 0], "class_photo": ids[perms["class"][idx], 0],
              "wrong_photo": ids[perms["other_class"][idx], 0]}
    used = np.unique(np.concatenate(list(donors.values())))
    loc = {n: np.searchsorted(used, a) for n, a in donors.items()}
    reader = VisualReadouts(next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt")))
    qh = capture(reader, qpaths, rich=True)
    ph = capture(reader, [paths["photo"][j] for j in used], rich=True)
    apaths = [p for p in data.evaluate.read(data.base.CACHE / "seen/rows.json") if p.split("/")[1] == "photo"]
    assert len(apaths) == 4096 and data.encode.rows_digest(apaths) == meta["ordered_paths_sha256"]
    ah = capture(reader, apaths, rich=False)
    mem = torch.load(data.base.REF / "anchors.pt", mmap=True, weights_only=True)
    mu, white, _ = geometry(mem["patch"])
    anchor_v = F.normalize((mem["patch"].cuda() - mu) @ white)
    static_a, static_l = ah["a"].cuda(), ah["length"].cuda()
    att = reader.blocks[-1].attn
    def output(z):
        return F.linear(z.flatten(1), att.out_proj.weight)
    hist, rr, maxerr = defaultdict(list), defaultdict(list), 0.
    for i in range(0, len(ql), 32):
        sl = slice(i, i + 32)
        c, a, v = (qh[n][sl].cuda() for n in ("c", "a", "v"))
        actual = block.head(reader, c, output(pooled(a, v)))
        maxerr = max(maxerr, float((actual - q["u"][sl]).abs().max()))
        assert maxerr < 2e-5
        geom = .5 * (q["b1_dual"][sl] @ g["h"].T + q["v"][sl] @ g["v"].T)
        mass = qp[sl].sort(dim=1, descending=True).values
        def record(tag, p):
            hist[tag].append(data.metric((p @ g["p"].T) * geom, ql[sl], gl, split, canonical=i % 256 == 0))
            target = reference[sl].argmax(1, keepdim=True)
            rr[tag].append((1 + (p > p.gather(1, target)).sum(1)).cpu())
        record("observed", qp[sl])
        w = (30 * (q["v"][sl] @ anchor_v.T)).softmax(1)
        # Predict the head properties on fixed photos without transferring any of their patch values.
        bundles = {"seen_visual": ((w @ static_a.flatten(1)).reshape_as(a), None, w @ static_l),
                   "seen_mean": (static_a.mean(0).expand_as(a), None, static_l.mean(0).expand(len(a), -1))}
        for name, keys in loc.items():
            ix = keys[sl]
            pc, pa, pv, pl = (ph[key][ix].cuda() for key in ("c", "a", "v", "length"))
            expected = g["u"][donors[name][sl]]
            maxerr = max(maxerr, float((block.head(reader, pc, output(pooled(pa, pv))) - expected).abs().max()))
            assert maxerr < 2e-5
            bundles[name] = (pa, pv, pl)
        for group, (pa, pv, pl) in bundles.items():
            for mode, changed in states(a, v, pa, pv, pl):
                pred = block.head(reader, c, output(changed))
                off = 100 * ((pred - q["u"][sl]) @ words.T)
                order = (qp[sl].clamp_min(1e-30).log() + off).argsort(1, descending=True)
                record(group + "/" + mode, data.ranks_with_weights(order, mass))
        if i % 256 == 0:
            print(split, i, round(time.monotonic() - start, 1), flush=True)
    arr = {n: torch.cat(v).numpy()[:, 0] for n, v in hist.items()}
    rank = {n: torch.cat(v).numpy().astype(np.uint16) for n, v in rr.items()}
    top = {n: {str(k): float((a <= k).mean()) for k in (1, 4, 8, 16)} for n, a in rank.items()}
    ci = {}
    for name in donors:
        for first, second in (("values","attention"), ("head_direction","head_length"), ("position","position_shifted")):
            ci[f"{name}/{first}_minus_{second}"] = data.base.ci(arr[name+"/"+first], arr[name+"/"+second], ql.numpy())
    data.save("head-pilot", split, hist, ql, gl, idx, classes, cov, meta,
              {**block.sources(), **data.sources(Path(__file__))},
              {"phase": "pilot", "paired_95ci": ci, "source_top_recovery": top, "privileged_groups": list(donors),
               "head_replay_error": maxerr, "b1_replay_error": err, "seconds": time.monotonic() - start},
              {"source_rank/" + n: a for n, a in rank.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=data.SPLITS, required=True)
    run(parser.parse_args().split)

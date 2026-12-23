"""Locate lexical identity errors at the two physical inputs of CLIP's last CLS readout."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.lexical_rank_calibration import common as data
from experiments.patch_context_transport import capture, study as context
from experiments.query_cue_dependence import crossover
from tf_sbir.single_noun import geometry
from tf_sbir.text_visual_fusion import VisualReadouts


def sources():
    return {**context.sources(), **data.sources(Path(__file__), Path(crossover.__file__))}


def head(reader, carrier, message):
    h = carrier + message
    layer = reader.blocks[-1]
    return F.normalize(reader.visual.ln_post(h + layer.mlp(layer.ln_2(h))) @ reader.visual.proj, dim=1)


def seen_states(meta):
    manifest = data.evaluate.read(data.base.CACHE / "seen/rows.json")
    rows = [p for p in manifest if p.split("/")[1] == "photo"]
    assert len(rows) == meta["rows"] == 4096 and data.encode.rows_digest(rows) == meta["ordered_paths_sha256"]
    through = data.evaluate.read(data.base.CACHE / "seen/ready.json")["through_chunk"]
    return context.collect(rows, through)


@torch.inference_mode()
def run(split):
    data.setup()
    start = time.monotonic()
    q, g, qp, ql, gl, paths, classes, cov, idx, meta, err, through = data.prepare(split, "full")
    words = data.word_banks()["source"]
    checkpoint = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    reader = VisualReadouts(checkpoint)
    cq, mq = context.collect(paths["sketch"], through)
    ca, ma = seen_states(meta)
    anchors = torch.load(data.base.REF / "anchors.pt", mmap=True, weights_only=True)
    amu, aw, _ = geometry(anchors["patch"])
    _, iw, _ = geometry(anchors["native"])
    visual_anchor = F.normalize((anchors["patch"].cuda() - amu) @ aw)
    text_anchor = F.normalize(anchors["native"].cuda() @ iw)
    orders, mass = {}, qp.sort(dim=1, descending=True).values
    corrected_probs = {}
    replay = float((head(reader, cq, mq) - q["u"]).abs().max())
    assert replay < 2e-5, replay

    def intervene(group, cc, mm, adapt_norm, actual=True):
        for comp in ("carrier", "patch", "both"):
            c = cc if comp in ("carrier", "both") else cq
            m = mm if comp in ("patch", "both") else mq
            if adapt_norm:
                if comp in ("carrier", "both"):
                    c = F.normalize(c, dim=1) * cq.norm(dim=1, keepdim=True)
                if comp in ("patch", "both"):
                    m = F.normalize(m, dim=1) * mq.norm(dim=1, keepdim=True)
            z = torch.cat([head(reader, x, y) for x, y in zip(c.split(256), m.split(256), strict=True)])
            # This difference vanishes if both physical inputs equal the sketch's inputs.
            offset = torch.cat([100 * (x @ words.T) for x in (z - q["u"]).split(128)])
            logits = qp.clamp_min(1e-30).log() + offset
            tag = group + "/" + comp
            orders[tag] = logits.argsort(1, descending=True)
            if actual:
                corrected_probs[tag] = logits.softmax(1)

    # These proposals see only a sketch and the same static bank of seen photos.
    for group, qvec, bank in (("seen_visual", q["v"], visual_anchor), ("seen_b1", q["b1_dual"], text_anchor)):
        cpart, mpart = [], []
        for x in qvec.split(128):
            weight = (30 * (x @ bank.T)).softmax(1)
            cpart.append(weight @ ca)
            mpart.append(weight @ ma)
        intervene(group, torch.cat(cpart), torch.cat(mpart), True)
    intervene("seen_mean", ca.mean(0).expand_as(cq), ma.mean(0).expand_as(mq), True)
    # The following assignments are used exclusively for the marked architectural diagnostics.
    source, ids, mask = data.source_photos(paths, g["p"])
    cg, mg = context.collect(paths["photo"], through)
    assert float((head(reader, cg, mg) - g["u"]).abs().max()) < 2e-5
    src = torch.from_numpy(ids[:, 0]).cuda()
    perms, _ = crossover.make_assignments(paths["sketch"], ql.numpy(), 0)
    for group, mapping in (("source", src), ("class_photo", src[perms["class"]]), ("wrong_photo", src[perms["other_class"]])):
        intervene(group, cg[mapping], mg[mapping], False, False)
    intervene("source_norm", cg[src], mg[src], True, False)
    peer = perms["instance"]
    intervene("redraw", cq[peer], mq[peer], False, False)
    print(split, "interventions ready", round(time.monotonic() - start, 1), flush=True)
    dtop = source.argmax(1)
    recovery = {}
    ranks = {}
    hist = defaultdict(list)
    original_order = qp.argsort(1, descending=True)
    for name, order in {"observed": original_order, **orders}.items():
        r = 1 + (order == dtop[:, None]).to(torch.int16).argmax(1)
        ranks["source_rank/" + name] = r.cpu().numpy().astype(np.uint16)
        recovery[name] = {str(k): float((r <= k).float().mean()) for k in (1, 4, 8, 16, 32)}
    for i in range(0, len(ql), 64):
        sl = slice(i, i + 64)
        geom = .5 * (q["b1_dual"][sl] @ g["h"].T + q["v"][sl] @ g["v"].T)
        def record(name, p):
            hist[name].append(data.metric((p @ g["p"].T) * geom, ql[sl], gl, split, canonical=i % 4096 == 0))
        record("observed", qp[sl])
        for name, order in orders.items():
            record(name, data.ranks_with_weights(order[sl], mass[sl]))
        for name, p in corrected_probs.items():
            record(name + "/all", p[sl])
        if i % 4096 == 0:
            print(split, i, flush=True)
    arr = {n: torch.cat(v).numpy()[:, 0] for n, v in hist.items()}
    ci = {g + "/carrier_minus_patch": data.base.ci(arr[g + "/carrier"], arr[g + "/patch"], ql.numpy())
          for g in ("source", "source_norm", "class_photo", "wrong_photo", "redraw", "seen_b1", "seen_visual", "seen_mean")}
    for name in ("source", "source_norm", "class_photo", "wrong_photo", "redraw"):
        ci[name + "/interaction"] = data.base.ci(arr[name + "/both"] - arr[name + "/carrier"],
                                               arr[name + "/patch"] - arr["observed"], ql.numpy())
    data.save("block", split, hist, ql, gl, idx, classes, cov, meta, sources(),
              {"paired_95ci": ci, "source_top_recovery": recovery, "b1_replay_error": err,
               "source_joined": len(ids), "multiple_sources": int((mask.sum(1) > 1).sum()),
               "head_reconstruction_max_error": replay, "privileged_groups": ["source", "source_norm", "class_photo", "wrong_photo", "redraw"],
               "seconds": time.monotonic() - start}, ranks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=data.SPLITS, required=True)
    run(parser.parse_args().split)

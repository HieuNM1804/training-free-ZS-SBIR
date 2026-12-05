"""Replace only the unobserved part of each patch message and measure both naming and image retrieval."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
import time

import numpy as np
import torch

from experiments.visual_patch_nullspace import common as shared

data = shared.data
DONORS = ("zero", "mean", "conditional")
ROUTES = ("joint", "skip", "mlp")
SIDES = ("query", "photo", "both")


def sources():
    return shared.sources(Path(__file__))


def select():
    files = [data.OUT / f"pilot-{s}.json" for s in data.SPLITS]
    records = [data.evaluate.read(f) for f in files]
    assert all(v["sources"] == sources() for v in records)
    mean = {n: np.mean([v["scores"][n] for v in records], axis=0).tolist() for n in records[0]["scores"]}
    chosen = {side: max((n for n in mean if n.startswith(side + "/")), key=lambda n: tuple(mean[n])) for side in SIDES}
    primary = max(chosen.values(), key=lambda n: tuple(mean[n]))
    data.encode.write_json(data.OUT / "shortlist.json", {"sources": sources(), "choices": chosen, "primary": primary,
                           "means": mean, "inputs": [data.encode.sha(f) for f in files]})
    print(chosen, primary, flush=True)


def plans(phase):
    if phase == "pilot":
        return ["/".join(a) for a in product(SIDES, DONORS, ROUTES, ("null",))], None
    lock = data.evaluate.read(data.OUT / "shortlist.json")
    assert lock["sources"] == sources()
    tags = set(lock["choices"].values())
    s, d, r, frame = lock["primary"].split("/")
    for other in ("null", "visible", "wrong", "whole", "opposite"):
        tags.add("/".join((s, d, r, other)))
    for route in ROUTES:
        tags.add("/".join((s, d, route, frame)))
    for source in ("zero", "mean", "conditional", "unpaired"):
        tags.add("/".join((s, source, r, frame)))
    return sorted(tags), lock["primary"]


def tables(x, role, tags, reader, save_native):
    unique = set()
    for tag in tags:
        side, donor, route, frame = tag.split("/")
        if side == "both" or (side == "query" and role == "source") or (side == "photo" and role == "target"):
            unique.add((donor, route, frame))
    prob, natives = {}, {}
    replay, leak, error = 0., 0., 0.
    for i in range(0, len(x["u"]), 128):
        sl = slice(i, i + 128)
        m = x["m"][sl]
        base = shared.model.output(reader.reader, x["c"][sl], m, torch.zeros_like(m), "joint")
        error = max(error, float((base-x["u"][sl]).abs().max()))
        targets = {k: reader.anchor(k, m, x["v"][sl]) for k in {n[0] for n in unique}}
        for key in unique:
            donor, route, frame = key
            p, u, delta = reader.updated(x, targets[donor], frame, route, role, sl)
            if key not in prob:
                prob[key] = torch.empty_like(x["lex"])
                if key in save_native:
                    natives[key] = torch.empty_like(x["u"])
            prob[key][sl] = p
            if key in save_native:
                natives[key][sl] = u
            if frame in ("null","opposite"):
                diff = delta @ reader.proj
                leak = max(leak, float((diff.norm(dim=1) / (m @ reader.proj).norm(dim=1).clamp_min(1e-10)).max()))
                replay = max(replay, float(diff.abs().max()))
    assert error < 2e-5 and leak < 2e-5, (error, leak)
    return prob, natives, {"head": error, "null_projection_max_abs": replay, "null_projection_relative_max": leak}


@torch.inference_mode()
def run(split, phase):
    data.setup()
    start = time.monotonic()
    tags, primary = plans(phase)
    q,g,ql,gl,paths,cls,cov,idx,meta,err,stats = shared.prepare(split, phase)
    reader = shared.Readout(meta)
    side = primary.split("/")[0] if primary else None
    kept = {tuple(primary.split("/")[1:])} if primary else set()
    pq, uq, qr = tables(q, "source", tags, reader, kept if side in ("query","both") else set())
    pg, ug, gr = tables(g, "target", tags, reader, kept if side in ("photo","both") else set())
    print(split, phase, "readout ready", round(time.monotonic()-start,1), qr, gr, flush=True)
    hist = defaultdict(list)
    for i in range(0, len(ql), 64):
        sl = slice(i,i+64)
        plain, geom = shared.base_scores(q,g,stats,sl,len(ql))
        def put(n, x):
            hist[n].append(data.metric(x, ql[sl], gl, split, canonical=i%4096 == 0))
        base = q["lex"][sl] @ g["lex"].T
        put("base", base * geom)
        if primary:
            put("base_no_density", base * plain)
            put("base_native_image", q["u"][sl] @ g["u"].T)
        for tag in tags:
            which, *spec = tag.split("/")
            key = tuple(spec)
            left = pq[key] if which in ("query","both") else q["lex"]
            right = pg[key] if which in ("photo","both") else g["lex"]
            w = left[sl] @ right.T
            put(tag, w * geom)
            if tag == primary:
                newq = uq[key] if which in ("query","both") else q["u"]
                newg = ug[key] if which in ("photo","both") else g["u"]
                put(tag + "/native_image", newq[sl] @ newg.T)
                put(tag + "/no_density", w * plain)
                put(tag + "/words", w)
        if i%4096 == 0:
            print(split, phase, i, flush=True)
    ci = {}
    if primary:
        arr = {n: torch.cat(v).numpy()[:,0] for n,v in hist.items()}
        prefix = primary.rsplit("/",1)[0]
        for ctrl in ("base", prefix+"/visible", prefix+"/wrong", prefix+"/opposite"):
            ci[ctrl] = data.base.ci(arr[primary], arr[ctrl], ql.numpy())
        ci["native_image"] = data.base.ci(arr[primary+"/native_image"], arr["base_native_image"], ql.numpy())
    data.save(phase,split,hist,ql,gl,idx,cls,cov,meta,sources(),{"phase":phase,"primary":primary,"choices":tags,
              "paired_95ci":ci,"query_invariance":qr,"gallery_invariance":gr,"b1_replay_error":err,
              "visible_rank":reader.visible.shape[1],"null_rank":reader.null.shape[1],"seconds":time.monotonic()-start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split",choices=data.SPLITS)
    parser.add_argument("--phase",choices=("pilot","full"),default="pilot")
    parser.add_argument("--shortlist",action="store_true")
    args = parser.parse_args()
    if args.shortlist:
        select()
    else:
        run(args.split,args.phase)

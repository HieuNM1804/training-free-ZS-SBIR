"""Audit source specificity on both full splits. The class labels enter only compare()."""

import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch

from experiments.spatial_evidence_crossover import encode as ex
from tf_sbir import spatial_evidence_crossover as model

data = ex.data
RANKS = ("photo", "sketch", "ratio", "shuffle", "reverse", "difference")
COLUMNS = ("own", "same", "win", "same_src", "win_src", "same_other", "win_other")
GROUPS = ("native_d", "native_p", "local", "reflected_p", "locked", "swapped")
CONTROLS = ("photo_p", "sketch_p", "photo_d", "sketch_d")
ANALYSIS = ("Use common photo prompt maps for the reader and provider effects. Repeat the "
            "paired probe with drawing prompt maps. Source comparisons against all other "
            "photo rows in class, separately photos with sketches and without. Reverse "
            "means sketch map queried by photo contrast, still photo prompt. Report the "
            "difference as a diagnostic, without protocol selection.")


def load(split):
    m = data.evaluate.read(ex.CACHE/f"{split}.json")
    assert m["plan"]==ex.PLAN and m["sources"]==ex.sources()
    def part(role):
        f = ex.CACHE/f"{split}-{role}.pt"
        assert data.encode.sha(f)==m["tensors"][role]
        return torch.load(f, map_location="cuda", weights_only=True)
    return part("sketch"), part("photo"), m


def pick(inputs, index):
    return {k:v[index] for k, v in inputs.items() if k in ("law", "detail", "basis", "profile_p", "profile_d")}


def matched(q, g):
    # Only the diagnostic below sees the matched source pair.
    laws = [q["law"], g["law"]]
    controls = []
    for which in CONTROLS:
        other, provider = (q, g) if which.startswith("photo") else (g, q)
        c = model.pair_probability(other["detail"], provider, which[-1])
        if which=="photo_p":
            response = torch.stack([model.response(z, c) for z in laws], 1)
            base = c
        a, b = laws
        combos = [(a[:, j], b[:, j]) for j in (0, 1, 6, 3)]
        combos.extend(((a[:, 6], b[:, 3]), (a[:, 3], b[:, 6])))
        controls.append(torch.stack([model.ratio(x, y, c) for x, y in combos], 1))
    q0, g0 = laws[0][:, 6].double(), laws[1][:, 3].double()
    q0, g0 = [x/x.sum(1, keepdim=True) for x in (q0, g0)]
    denominator = torch.stack(((g0*base).sum(1), (q0*base).sum(1)), 1)
    offset = (q0*g0*base).sum(1)[:, None]/denominator-(q0*g0).sum(1)[:, None]
    return dict(response=response, controls=torch.stack(controls, 1), shift=offset)


@torch.inference_mode()
def run(split, commit):
    data.setup()
    q, g, m = load(split)
    _, _, ql, gl, paths, classes, coverage = data.evaluate.load_split(data.base.CACHE, split)
    assert m["coverage"]==coverage and (len(ql),len(gl))==(len(q["law"]), len(g["law"]))
    src = ex.original.pilot.origin.previous.original.match(paths, ql, gl).cuda()
    ql, gl = ql.cuda(), gl.cuda()
    assert torch.equal(ql, gl[src])
    is_source = torch.zeros_like(gl, dtype=torch.bool)
    is_source[src] = True
    wrong = torch.randperm(601, generator=torch.Generator().manual_seed(42)).cuda()
    hist = defaultdict(list)
    for i in range(0,len(ql), 128):
        sl = slice(i,i+128)
        probe = pick(q, sl)
        panels = defaultdict(list)
        for j in range(0,len(gl), 512):
            z = model.diagnostics(probe, pick(g, slice(j,j+512)), wrong)
            for k,v in z.items():
                panels[k].append(v)
        for key in RANKS:
            score = torch.cat(panels[key], 1)
            assert torch.isfinite(score).all()
            diag = model.compare(score, src[sl], ql[sl], gl, is_source)
            hist[key].append(diag.cpu())
        for key, rows in matched(probe, pick(g, src[sl])).items():
            hist[key].append(rows.float().cpu())
        if i%1024==0:
            print(split, "queries", i, flush=True)
    arrays = dict(query_index=np.arange(len(ql)), class_id=ql.cpu().numpy(),
                  source_id=src.cpu().numpy(), photo_class=gl.cpu().numpy())
    arrays.update({k:torch.cat(items).numpy() for k,items in hist.items()})
    print("response", arrays["response"].mean(0, dtype=float), flush=True)
    print("log ratio", arrays["controls"].mean(0, dtype=float), flush=True)
    for key in RANKS:
        print(key, np.nanmean(arrays[key], axis=0, dtype=float), flush=True)
    f = data.OUT/f"probe-{split}.npz"
    np.savez_compressed(f, **arrays)
    m["sources"].update(ex.original.common.sources(Path(__file__), Path(model.__file__)))
    m.update(commit=commit, controls=CONTROLS, groups=GROUPS, ranks=RANKS, columns=COLUMNS,
             analysis=ANALYSIS, npz_sha256=data.encode.sha(f))
    data.encode.write_json(f.with_suffix(".json"), m)
    print("ready", split, f.stat().st_size)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    parser.add_argument("commit")
    args = parser.parse_args()
    run(args.split, args.commit)

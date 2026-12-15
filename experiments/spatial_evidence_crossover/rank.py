"""Factor concentration, name order and spatial direction for source wins."""

import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch

from experiments.spatial_evidence_crossover import study
from tf_sbir import spatial_rank_exchange as exchange


data = study.data
PLAN = ("Follow-up to the crossover, all rows of both splits. For a sketch and photo "
        "on the same photo map, assign the sorted probability spectrum from either "
        "side in the order of either side. H1: among other sources within class, "
        "word order contributes more than spectrum to the win-rate difference yy-pp "
        "on both locked heads and on common native photo-prompt heads. H2: yy retains "
        "an advantage over uniform and radius, and over the winning photo word alone. "
        "H3: replacing asin by its linear term preserves at least 95 percent of yy's "
        "above-chance source win advantage. Report unit direction separately. No retrieval "
        "selection. Stable sort by vocabulary index if tied. All names kept.")
COLUMNS = ("own", "same_src", "win_src", "win", "win_other")


def slice_views(full, region):
    return {key:tuple(x[region] for x in items) for key,items in full.items()}


@torch.inference_mode()
def run(split, commit):
    data.setup()
    q, g, m = study.load(split)
    _, _, ql, gl, paths, classes, coverage = data.evaluate.load_split(data.base.CACHE, split)
    assert m["coverage"]==coverage and len(ql)==m["queries"] and len(gl)==m["photos"]
    src = study.ex.original.pilot.origin.previous.original.match(paths, ql, gl).cuda()
    ql, gl = ql.cuda(), gl.cuda()
    assert torch.equal(ql, gl[src])
    is_source = torch.zeros_like(gl, dtype=torch.bool)
    is_source[src] = True
    p = exchange.views(dict(law=q["law"], locked=6))
    y = exchange.views(dict(law=g["law"], locked=3))
    hist = defaultdict(list)
    # All ranking scores below are calculated without access to the labels.
    for i in range(0,len(ql),128):
        sl = slice(i,i+128)
        panels = defaultdict(list)
        for j in range(0,len(gl),384):
            ix = slice(j, j+384)
            scores = exchange.table({"detail":q["detail"][sl]},
                                    {"basis":g["basis"][ix], "profile_p":g["profile_p"][ix]},
                                    slice_views(p, sl), slice_views(y, ix))
            for key, value in scores.items():
                panels[key].append(value)
        for key in exchange.KEYS:
            score = torch.cat(panels[key],1)
            diag = study.model.compare(score, src[sl], ql[sl], gl, is_source)
            assert torch.isfinite(diag).all()
            hist[key].append(diag[:,[0,3,4,2,6]].cpu())
        if i%2048==0:
            print(split, "rows", i, flush=True)
    arrays = dict(query_index=np.arange(len(ql)), class_id=ql.cpu().numpy(), source_id=src.cpu().numpy())
    arrays["agree"] = torch.stack([p[k][3]==y[k][3][src] for k in ("locked","native")],1).cpu().numpy()
    arrays["strength"] = (g["profile_p"]@y["locked"][0][:,:,None]).norm(dim=1)[:,0].cpu().numpy()
    for key in exchange.KEYS:
        values = torch.cat(hist[key]).numpy()
        arrays[key] = values
        print(key, values.mean(0,dtype=float), flush=True)
    f = data.OUT/f"rank-{split}.npz"
    np.savez_compressed(f, **arrays)
    m["sources"].update(study.ex.original.common.sources(Path(__file__), Path(exchange.__file__),
                                                         Path(study.__file__), Path(study.model.__file__)))
    m.update(commit=commit, keys=exchange.KEYS, columns=COLUMNS,
             test=PLAN, npz_sha256=data.encode.sha(f))
    data.encode.write_json(f.with_suffix(".json"), m)
    print("ready", split, f.stat().st_size)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    parser.add_argument("commit")
    args = parser.parse_args()
    run(args.split, args.commit)

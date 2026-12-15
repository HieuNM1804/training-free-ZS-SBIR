"""Endpoint span audit. No noun probabilities enter the scores."""

import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch

from experiments.spatial_evidence_crossover import study
from tf_sbir import spatial_projection_parts as model


data = study.data
PLAN = ("Full split mechanism check after the radius control led rank exchange. "
        "H1: squared projection beats the first QR column, texture cosine and reversed roles "
        "in within-class source-vs-source wins. H2: the hollow interaction alone beats "
        "leverage alone. H3: subtracting the ring-preserving null reduces source-agnostic "
        "preference across queries and keeps more than half of the advantage over chance. "
        "Track the first two columns, remaining columns alone, third column alone and "
        "shuffled positions. Compare with word evidence and the block-0 to 8 relation. "
        "No candidate, no tuning, no TU.")
COLUMNS = ("own", "same_src", "win_src", "win", "win_other", "within_rank", "global_rank")


def pack(block):
    return model.encode(block["detail"], block["basis"])


@torch.inference_mode()
def run(split, commit):
    data.setup()
    q, g, m = study.load(split)
    _, _, ql, gl, paths, classes, coverage = data.evaluate.load_split(data.base.CACHE, split)
    assert coverage==m["coverage"]
    src = study.ex.original.pilot.origin.previous.original.match(paths, ql, gl).cuda()
    ql, gl = ql.cuda(), gl.cuda()
    is_source = torch.zeros_like(gl, dtype=torch.bool)
    is_source[src] = True
    banks = []
    for vals in (q,g):
        block = defaultdict(list)
        for i in range(0,len(vals["detail"]), 512):
            for k,v in pack({t:vals[t][i:i+512] for t in ("detail","basis")}).items():
                block[k].append(v)
        banks.append({k:torch.cat(v) for k,v in block.items()})
    q,g = banks
    for b in banks:
        assert (b["mean"]-3/48).abs().max()<1e-6
        norm = b["detail"].norm(dim=1)
        # A constant contrast map is zero. No term requires a unit photo contrast.
        assert ((norm==0)|((norm-1).abs()<1e-5)).all()
    assert (q["detail"].norm(dim=1)-1).abs().max()<1e-5
    m["zero_detail"] = [int((b["detail"].norm(dim=1)==0).sum()) for b in banks]
    print("zero detail, kept",m["zero_detail"],flush=True)
    idx = torch.randperm(49,generator=torch.Generator().manual_seed(42)).cuda()
    shell = model.rings(idx.device)
    hist, sums, sq = defaultdict(list), {}, {}
    for i in range(0,len(ql),128):
        sl = slice(i,i+128)
        rows = {k:v[sl] for k,v in q.items()}
        scores = model.scores(rows,g,idx,shell)
        for key in model.KEYS:
            s = scores[key]
            diag = study.model.compare(s,src[sl],ql[sl],gl,is_source)
            extra = study.ex.original.pilot.origin.rows(s,src[sl],ql[sl],gl)
            assert torch.isfinite(diag).all()
            hist[key].append(torch.cat((diag[:,[0,3,4,2,6]],extra[:,4:6]),1).cpu())
            a = s.double()
            a = a-a.mean(1,keepdim=True)
            sums[key] = sums.get(key,0)+a.sum(0)
            sq[key] = sq.get(key,0)+a.square().sum()
        if i%2048==0:
            print(split,i,flush=True)
    arrays = dict(query_index=np.arange(len(ql)), class_id=ql.cpu().numpy(), source_id=src.cpu().numpy())
    for key in model.KEYS:
        z = arrays[key] = torch.cat(hist[key]).numpy()
        common = sums[key].square().sum()/len(ql)
        arrays[key+"_energy"] = torch.stack((common, sq[key])).cpu().numpy()
        print(key, z[:,2:4].mean(0,dtype=float), (z[:,-1]<=10).sum(), float(common/sq[key]), flush=True)
    f = data.OUT/f"parts-{split}.npz"
    np.savez_compressed(f, **arrays)
    m["sources"].update(study.ex.original.common.sources(Path(__file__), Path(model.__file__),
                                                         Path(study.__file__), Path(study.model.__file__)))
    m.update(commit=commit, keys=model.KEYS, columns=COLUMNS, test=PLAN, npz_sha256=data.encode.sha(f))
    data.encode.write_json(f.with_suffix(".json"),m)
    print("ready",split,f.stat().st_size)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("sketchy_1", "sketchy_2"))
    parser.add_argument("commit")
    args = parser.parse_args()
    run(args.split, args.commit)

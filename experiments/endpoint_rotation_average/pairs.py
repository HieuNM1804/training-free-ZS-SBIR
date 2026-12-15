"""Cross detail, name law, and physical source photo within fixed diagnostic panels."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.endpoint_rotation_average import study
from tf_sbir import endpoint_rotation_pairs as model

ex,data = study.ex,study.data
PLAN = ("All ordered same-class query pairs at distinct source photos, each other photo "
        "with equal weight. Also include all distinct redraws of the same source. "
        "H1: for the observed-minus-rotation residual the correct bijection beats chance "
        "and the scrambled control on both splits, even after additive photo preference cancels. "
        "H2: for the actual source, matching both sketches' words with their own detail beats "
        "crossing the two laws more than half the time, on both between-source and redraw "
        "panels. H3: when choosing between the two different sources the correct word laws "
        "improve the assignment over exchanged laws. Check common native prompt, uniform photo, "
        "shuffled axes. Diagnostic only. No retrieval score uses another drawing.")
EXTRA = ("energy","locked","locked_residual")


@torch.inference_mode()
def run(split,commit):
    data.setup()
    q,g,stored,m = study.load(split)
    _,_,ql,gl,paths,classes,coverage = data.evaluate.load_split(data.base.CACHE,split)
    assert coverage==m["coverage"]
    src = ex.original.pilot.origin.previous.original.match(paths,ql,gl).cuda()
    sphere = stored["matrix"][:,m["models"].index("spherical")].float()
    wrong = torch.randperm(601,generator=torch.Generator().manual_seed(42)).cuda()
    arrays = dict(query_index=np.arange(len(ql)),class_id=ql.cpu().numpy(),source_id=src.cpu().numpy())
    classes = ql.cuda()
    assert torch.equal(gl.cuda()[src],classes)
    keys = (*study.model.NAMES,*EXTRA)
    # Restrict tables only for this paired analysis. No scores are written back to the index.
    for label in torch.unique(classes):
        ix = torch.where(classes==label)[0]
        rows,idx = torch.unique(src[ix],return_inverse=True)
        assert len(rows)==100
        w = model.weights(idx)
        values = {}
        p = q["law"][ix,6]
        y = g["law"][rows,3]
        s,basis,profile = q["detail"][ix],g["basis"][rows],g["profile_p"][rows]
        z,overlap,err,low = study.model.scores(p,y,s,basis,profile,sphere[rows],wrong)
        assert err.max()<3e-6 and low>0
        kl = ex.prev.reflected_retrieval.gaussian.divergence(q["inverse"][ix],q["logdet"][ix],
                                                             g["covariance"][rows],g["logdet"][rows])
        geom = ((q["point"][ix]@g["point"][rows].T+q["visual"][ix]@g["visual"][rows].T)/2)*(-kl).exp()
        z["energy"] = (s@basis).square().sum(2).T
        z["locked"] = geom*overlap
        z["locked_residual"] = z["locked"]*(1+z["residual"])
        for k in keys:
            values[k] = model.paired(z[k],idx,w[0])
        for tag in model.ARMS:
            if tag=="native":
                a,h = q["law"][ix,1],g["law"][rows,1]
            else:
                a,h = p,y
            if tag=="uniform":
                h = torch.full_like(y,1/601)
            block = profile[:,:,wrong] if tag=="shuffled" else profile
            first,second = model.crossed(s.double(),a.double(),basis.double(),block.double(),h.double(),idx,w)
            values["other_"+tag] = first
            values["redraw_"+tag] = second
        for k,v in values.items():
            if k not in arrays:
                arrays[k] = np.zeros((len(ql),v.shape[1]),dtype=np.float32)
            arrays[k][ix.cpu().numpy()] = v.float().cpu().numpy()
        print(split,int(label),len(ix),values["residual"][:,2].mean().item(),
              values["redraw_locked"][:,7].mean().item(),flush=True)
    f = data.OUT/f"pairs-{split}.npz"
    np.savez_compressed(f,**arrays)
    m["sources"].update(ex.original.common.sources(Path(__file__), Path(study.__file__),
                        Path(study.model.__file__),Path(study.prior.__file__),Path(model.__file__)))
    m.update(commit=commit,branch=study.BRANCH,design=PLAN,keys=keys,arms=model.ARMS,fields=model.FIELDS,
             cross=model.CROSS,npz_sha256=data.encode.sha(f))
    data.encode.write_json(f.with_suffix(".json"),m)
    print("ready",split,f.stat().st_size,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    parser.add_argument("commit")
    args = parser.parse_args()
    run(args.split,args.commit)

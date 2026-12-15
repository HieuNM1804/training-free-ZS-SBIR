"""Reconcile two-neighbour controls with official AP for the fixed pilot."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.conditional_noun_concentration import change
from tf_sbir import collision_prefix as model

ex,data,study = change.ex,change.data,change.study
PLAN = ("Recheck the signed collision adjustment without changing scores. Split AP by each "
        "rank prefix with a separate AP@200 boundary and denominator term. Allocate "
        "the change to positives supported by the original log WG brackets versus the "
        "remaining positives, separately inside and outside the precision window. "
        "H1: the two-neighbour gain is not representative of net AP movement for the "
        "entire supported head. H2: queries with no supported positives in the initial "
        "precision window account for a net loss on each split. Report AP and precision "
        "changes, including reverse, without selecting or tuning any score.")


@torch.inference_mode()
def run(split,commit):
    data.setup()
    ex.CACHE = Path("/kaggle/working/spatial-evidence-crossover/encoded")
    q,g,m = study.study.load(split)
    _,_,ql,gl,paths,classes,coverage = data.evaluate.load_split(data.base.CACHE,split)
    ids = ex.original.probe.pilot(paths["sketch"])
    f = data.OUT/f"change-{split}.npz"
    prior = data.evaluate.read(f.with_suffix(".json"))
    assert data.encode.sha(f)==prior["npz_sha256"]
    head,cut = (100,None) if split=="sketchy_1" else (200,200)
    assert coverage==m["coverage"]
    original = np.load(f)
    np.testing.assert_array_equal(ids,original["query_index"])
    hist = {k:[] for k in ("release","concentrate","release_groups","concentrate_groups")}
    p,y = q["law"][:,6].double(),g["law"][:,3].double()
    for i in range(0,len(ids),32):
        sl = slice(i,i+32)
        ix = ids[sl]
        kl = ex.prev.reflected_retrieval.gaussian.divergence(q["inverse"][ix],q["logdet"][ix],
                                                             g["covariance"],g["logdet"])
        geom = ((q["point"][ix]@g["point"].T+q["visual"][ix]@g["visual"].T)/2)*(-kl).exp()
        z = study.model.measures(p[ix],y,geom.double())
        x = change.model.interventions(z)
        for key in ("release","concentrate"):
            scalar,groups = model.audit(x["own"],x[key],ql[ix].cuda(),gl.cuda(),head,cut,
                                        torch.from_numpy(original["brackets"][sl]))
            hist[key].append(scalar)
            hist[key+"_groups"].append(groups)
        if i%256==0:
            print(split,i,flush=True)
    arrays = {k:original[k] for k in ("class_id","source_id","query_index")}
    for k,values in hist.items():
        arrays[k] = torch.cat(values).numpy()
        print(k,arrays[k].mean(0),flush=True)
    dest = data.OUT/f"prefix_v2-{split}.npz"
    np.savez_compressed(dest,**arrays)
    prior["sources"].update(ex.original.common.sources(Path(__file__),Path(model.__file__)))
    prior.update(prefix_commit=commit,check=PLAN,parts=model.COLUMNS,terms=model.GROUPS,
                 reference=prior["npz_sha256"],npz_sha256=data.encode.sha(dest))
    data.encode.write_json(dest.with_suffix(".json"),prior)
    print("ready",split,dest.stat().st_size)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    parser.add_argument("commit")
    args = parser.parse_args()
    run(args.split,args.commit)

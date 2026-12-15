"""Decompose the assignment-averaged axis control on full original galleries."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.conditional_spatial_axis import null_capture as null, study
from tf_sbir import spatial_evidence_crossover as probe

ex, data = study.ex, study.data
KEYS = null.model.KEYS
COLUMNS = ("own", "same_src", "win_src", "win", "win_other")


def load(split):
    ex.CACHE = Path("/kaggle/working/spatial-evidence-crossover/encoded")
    q,g,old = study.prior.load(split)
    m = data.evaluate.read(null.CACHE/f"{split}.json")
    f = null.CACHE/f"{split}.pt"
    assert m["tensors"]==old["tensors"] and m["matrix_sha256"]==data.encode.sha(f)
    assert m["sources"]==null.sources() and m["inquiry"]==null.PLAN
    stored = torch.load(f,map_location="cuda",weights_only=True)
    err = (stored["basis"]-g["basis"].double()).abs().max()
    directions = g["profile_p"]
    gram = (directions@directions.transpose(1,2))/directions.shape[2]
    error = (gram-stored["matrix"][:,0]).abs().max()
    print("matrix and basis replay",float(error),float(err),flush=True)
    assert err<1e-5 and error<1e-5
    m.update(matrix_replay=[float(error),float(err)])
    return q,g,stored,m


def shape(rows):
    deviations = rows-rows[:,0:1]
    return deviations.square().sum((2,3))


@torch.inference_mode()
def run(split,commit):
    data.setup()
    q,g,stored,m = load(split)
    _,_,ql,gl,paths,classes,coverage = data.evaluate.load_split(data.base.CACHE,split)
    assert coverage==m["coverage"]
    ids = ex.original.probe.pilot(paths["sketch"])
    flag = np.zeros(len(ql),dtype=bool)
    flag[ids]=True
    src = ex.original.pilot.origin.previous.original.match(paths,ql,gl).cuda()
    is_source = torch.zeros(len(gl),device="cuda",dtype=torch.bool)
    is_source[src] = True
    arrays = dict(query_index=np.arange(len(ql)),class_id=ql.cpu().numpy(),source_id=src.cpu().numpy(),
                  pilot=ids,errors=shape(stored["matrix"]).float().cpu().numpy())
    print("mean squared error",arrays["errors"].mean(0,dtype=float),flush=True)
    probes = stored["matrix"].float()
    basis = stored["basis"].float()
    scores, pilots, results = defaultdict(list), defaultdict(list), {}
    for i in range(0,len(ql),128):
        sl = slice(i,i+128)
        subset = np.flatnonzero(flag[sl])
        labels = ql[sl]
        dot = q["detail"][sl]@basis
        outer = (dot[:,:,:,None]*dot[:,:,None,:]).flatten(2)
        energy = dot.square().sum(2)
        all_scores = 1.5*(outer@probes.flatten(2).transpose(1,2))-.5*energy[:,:,None]
        use = ids[(ids>=i)&(ids<i+128)]
        if len(use):
            kl = ex.prev.reflected_retrieval.gaussian.divergence(q["inverse"][use],q["logdet"][use],
                                                                 g["covariance"],g["logdet"])
            base = ((q["point"][use]@g["point"].T+q["visual"][use]@g["visual"].T)/2)*(-kl).exp()
            own = (q["law"][use,6]@g["law"][:,3].T)*base
        for j,key in enumerate(KEYS):
            x = all_scores[:,:,j].T
            diag = probe.compare(x,src[sl],labels.cuda(),gl.cuda(),is_source)
            assert torch.isfinite(diag).all()
            scores[key].append(diag[:,[0,3,4,2,6]].cpu())
            if len(use):
                combined = own*(1+x[subset])
                row = ex.original.pilot.origin.rows(combined,src[use],ql[use].cuda(),gl.cuda())
                ap = data.metric(combined.cpu(),ql[use],gl,split,canonical=(i==0))
                pilots[key].append(torch.cat((ap,row.cpu()),1))
        if i%2048==0:
            print(split,i,flush=True)
    for key in KEYS:
        arrays[key] = torch.cat(scores[key]).numpy()
        a = arrays["pilot_"+key] = torch.cat(pilots[key]).numpy()
        results[key] = dict(**ex.original.summarize(a),win=float(a[:,5].mean(dtype=float)))
        print(key,arrays[key].mean(0,dtype=float),results[key],flush=True)
    f = data.OUT/f"origin-{split}.npz"
    np.savez_compressed(f,**arrays)
    m["sources"].update(ex.original.common.sources(Path(__file__)))
    m.update(commit=commit,columns=COLUMNS,panel=len(ids),results=results,npz_sha256=data.encode.sha(f))
    data.encode.write_json(f.with_suffix(".json"),m)
    print("ready",f.stat().st_size)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    parser.add_argument("commit")
    args = parser.parse_args()
    run(args.split,args.commit)

"""The word-axis score under joint rotations fixing the two CLIP endpoints."""

import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch

from experiments.conditional_spatial_axis import null_probe as prior
from tf_sbir import endpoint_rotation_average as model

ex, data = prior.ex, prior.data
BRANCH = "research/endpoint-rotation-average"
PLAN = ("Follow-up to Gaussian diagnostic. Split each word-axis score into its exact "
        "rotation mean fixing both endpoints and its directional residual. H1: actual "
        "word score exceeds the rotation mean on true source pairs in expectation. "
        "H2: residual beats chance and word-shuffled residual comparing the other 99 "
        "sources in class. H3: the vote residual after subtracting photo-only preference "
        "retains at least half of the matched-word residual's above-chance wins. Test "
        "each split separately. Keep calibrated orientation candidate WG times "
        "(1 + matched squared response - rotation expectation), compare reversed, "
        "shuffled, axis, permutation residual, exact mean and WG. Full category trial "
        "only for that candidate if both pilot mAP >75, equal-split mean AP improves "
        "over WG, axis, exact rotation mean and shuffled, both wins exceed WG and "
        "reversed, total source hits at least match WG. No tuning or TU.")
CONTROLS = ("own", "axis", "invariant", "residual", "negative", "assignment_residual",
            "photo_residual", "scrambled", "vote")
COLUMNS = ("own", "same_src", "win_src", "win", "win_other")


def load(split):
    prior.null.CACHE = Path("/kaggle/working/conditional-spatial-axis/nuisance")
    return prior.load(split)


def scores(q,g,m,sl,wrong):
    buffers = defaultdict(list)
    err = q["detail"].new_zeros(6)
    minimum = q["detail"].new_ones(())
    for i in range(0,len(g["law"]),512):
        ix = slice(i,i+512)
        p,y = q["law"][sl,6],g["law"][ix,3]
        z,w,diff,small = model.scores(p,y,q["detail"][sl],g["basis"][ix],g["profile_p"][ix],m[ix],wrong)
        err = torch.maximum(err,diff)
        minimum = torch.minimum(minimum,small)
        for k,v in {**z,"w":w}.items():
            buffers[k].append(v)
    return {k:torch.cat(v,1) for k,v in buffers.items()},err,minimum


@torch.inference_mode()
def run(split,commit):
    data.setup()
    q,g,stored,m = load(split)
    _,_,ql,gl,paths,classes,coverage = data.evaluate.load_split(data.base.CACHE,split)
    assert coverage==m["coverage"]
    spherical = stored["matrix"][:,m["models"].index("spherical")].float().contiguous()
    ids = ex.original.probe.pilot(paths["sketch"])
    src = ex.original.pilot.origin.previous.original.match(paths,ql,gl).cuda()
    is_source = torch.zeros(len(gl),device="cuda",dtype=torch.bool)
    is_source[src] = True
    wrong = torch.randperm(601,generator=torch.Generator().manual_seed(42)).cuda()
    arrays = dict(query_index=np.arange(len(ql)),class_id=ql.cpu().numpy(),source_id=src.cpu().numpy(),pilot=ids)
    hist, pilots, results = defaultdict(list),defaultdict(list),{}
    maxerr, overlap = spherical.new_zeros(6),spherical.new_ones(())
    for i in range(0,len(ql),128):
        sl = slice(i,i+128)
        z,diff,minimum = scores(q,g,spherical,sl,wrong)
        maxerr = torch.maximum(maxerr,diff)
        overlap = torch.minimum(overlap,minimum)
        for key in model.NAMES:
            diag = prior.probe.compare(z[key],src[sl],ql[sl].cuda(),gl.cuda(),is_source)
            assert torch.isfinite(diag).all()
            hist[key].append(diag[:,[0,3,4,2,6]].cpu())
        use = ids[(ids>=i)&(ids<i+128)]
        if len(use):
            kl = ex.prev.reflected_retrieval.gaussian.divergence(q["inverse"][use],q["logdet"][use],
                                                                 g["covariance"],g["logdet"])
            base = ((q["point"][use]@g["point"].T+q["visual"][use]@g["visual"].T)/2)*(-kl).exp()
            w = z["w"][use-i]
            own = w*base
            for key in CONTROLS:
                if key=="own":
                    s = own
                elif key=="negative":
                    s = own*(1-z["residual"][use-i])
                else:
                    name = {"vote":"name_only","axis":"word"}.get(key,key)
                    s = own*(1+z[name][use-i])
                diag = ex.original.pilot.origin.rows(s,src[use],ql[use].cuda(),gl.cuda())
                ap = data.metric(s.cpu(),ql[use],gl,split,canonical=(i==0))
                pilots[key].append(torch.cat((ap,diag.cpu()),1))
        if i%2048==0:
            print(split,i,flush=True)
    assert maxerr.max()<3e-6 and overlap>0,(maxerr,overlap)
    for key in model.NAMES:
        val = arrays[key] = torch.cat(hist[key]).numpy()
        print(key,val.mean(0,dtype=float),flush=True)
    for key in CONTROLS:
        val = arrays["pilot_"+key] = torch.cat(pilots[key]).numpy()
        results[key] = dict(**ex.original.summarize(val),win=float(val[:,5].mean(dtype=float)))
        print("pilot",key,results[key],flush=True)
    f = data.OUT/f"rotation-{split}.npz"
    np.savez_compressed(f,**arrays)
    m["sources"].update(ex.original.common.sources(Path(__file__), Path(prior.__file__), Path(model.__file__)))
    m.update(commit=commit,branch=BRANCH,design=PLAN,columns=COLUMNS,keys=model.NAMES,controls=CONTROLS,
             panel=len(ids),results=results,npz_sha256=data.encode.sha(f),maxerr=maxerr.tolist(),
             overlap=float(overlap))
    data.encode.write_json(f.with_suffix(".json"),m)
    print("ready",split,f.stat().st_size)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    parser.add_argument("commit")
    args = parser.parse_args()
    run(args.split,args.commit)

"""Where does the sensitivity to a sketch's noun law first appear?"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.endpoint_rotation_average import study
from tf_sbir import endpoint_sketch_exchange as model
from tf_sbir.text_visual_fusion import TextQuery

ex,data = study.ex,study.data
PLAN = ("All sketches as diagnostic donors after scoring. For each query fix its actual source "
        "photo and change only the sketch law or detail to that of another drawing of the same "
        "photo, of a different photo of the same class, or of a different class. Weight each "
        "source equally in each opponent panel. H1: W and strong B1 show a greater difference "
        "between same-class-peer and different-class wins than between redraw and peer wins. "
        "H2: for the conditional squared directional response, the peer-to-different-class "
        "increment is positive and larger for a word swap than for a detail swap. H3: the "
        "conditional word swap is more sensitive to the other class than a shuffled-axis "
        "control. Compare native and unconditional words, unnormalized joint, exact "
        "projection, cosine and matched detail. No selection, tuning or retrieval using "
        "another sketch.")


@torch.inference_mode()
def run(split,commit):
    data.setup()
    q,g,stored,m = study.load(split)
    nq,ng,ql,gl,paths,classes,coverage = data.evaluate.load_split(data.base.CACHE,split)
    assert coverage==m["coverage"]
    src = ex.original.pilot.origin.previous.original.match(paths,ql,gl).cuda()
    assert torch.equal(gl.cuda()[src],ql.cuda())
    arrays = dict(query_index=np.arange(len(ql)),class_id=ql.cpu().numpy(),source_id=src.cpu().numpy())
    b1 = data.base.historical()(TextQuery(data.ROOT/"baselines/text601_k8_sum/constants.pt"),nq["native"],601,30)
    wrong = torch.randperm(601,generator=torch.Generator().manual_seed(42)).cuda()
    hist = defaultdict(list)
    detail = q["detail"].double()
    p = q["law"][:,6].double()
    native = q["law"][:,1].double()
    err = detail.new_zeros(())
    for i in range(0,len(ql),192):
        rows = torch.arange(i,min(i+192,len(ql)),device=src.device)
        ix = src[rows]
        basis,profile = g["basis"][ix].double(),g["profile_p"][ix].double()
        sphere = stored["matrix"][ix,m["models"].index("spherical")]
        scores = model.exchanges(detail,p,g["law"][ix,3].double(),basis,profile,sphere,wrong,rows,True)
        scores["native"] = model.exchanges(detail,native,g["law"][ix,1].double(),basis,profile,sphere,wrong,rows)
        scores["b1"] = ng["native"][ix].double()@b1.double().T
        scores["cosine"] = ng["native"][ix].double()@nq["native"].double().T
        weights = model.panels(ql.cuda(),src,rows)
        for k in model.KEYS:
            v = model.summarize(scores[k],rows,weights)
            assert torch.isfinite(v).all()
            hist[k].append(v.float().cpu())
        err = torch.maximum(err,(hist["detail"][-1][:,0]-hist["conditional"][-1][:,0]).abs().max().cuda())
        if i%1920==0:
            print(split,i,float(err),flush=True)
    assert err<1e-6
    for k in model.KEYS:
        val = arrays[k] = torch.cat(hist[k]).numpy()
        print(k,val.mean(0,dtype=float),flush=True)
    f = data.OUT/f"donors-{split}.npz"
    np.savez_compressed(f,**arrays)
    m["sources"].update(ex.original.common.sources(Path(__file__), Path(study.__file__),
                        Path(study.model.__file__),Path(study.prior.__file__),Path(model.__file__)))
    m.update(commit=commit,branch=study.BRANCH,design=PLAN,keys=model.KEYS,fields=model.FIELDS,
             discrepancy=float(err),npz_sha256=data.encode.sha(f))
    data.encode.write_json(f.with_suffix(".json"),m)
    print("ready",split,f.stat().st_size,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    parser.add_argument("commit")
    args = parser.parse_args()
    run(args.split,args.commit)

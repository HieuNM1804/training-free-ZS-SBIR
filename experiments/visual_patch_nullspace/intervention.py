"""Move a sketch within its exact visual equivalence class using independently identified donors."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.query_cue_dependence import crossover
from experiments.visual_patch_nullspace import common as shared

data = shared.data


@torch.inference_mode()
def run(split):
    data.setup()
    start = time.monotonic()
    q,g,ql,gl,paths,classes,coverage,idx,meta,err,cov = shared.prepare(split,"full")
    r = shared.Readout(meta)
    ref, ids, mask = data.source_photos(paths, g["p"])
    src = torch.from_numpy(ids[:,0]).cuda()
    perm,_ = crossover.make_assignments(paths["sketch"], ql.numpy(), 0)
    donors = {"source":g["m"][src], "class_photo":g["m"][src[perm["class"]]],
              "wrong_photo":g["m"][src[perm["other_class"]]], "redraw":q["m"][perm["instance"]]}
    direct = {"source":g["u"][src], "class_photo":g["u"][src[perm["class"]]],
              "wrong_photo":g["u"][src[perm["other_class"]]], "redraw":q["u"][perm["instance"]]}
    hist, samples = defaultdict(list), defaultdict(list)
    maximum = {"raw_projection_relative":0., "normalized_patch_l2":0., "white_patch_l2":0., "sum_of_parts":0.}
    for i in range(0,len(ql),64):
        sl = slice(i,i+64)
        _,geom = shared.base_scores(q,g,cov,sl,len(ql))
        m = q["m"][sl]
        raw = m @ r.proj
        native_patch = F.normalize(raw)
        white = F.normalize((native_patch-r.white_mu)@r.white)
        def measure(tag, p, u, ap=True):
            if ap:
                hist[tag].append(data.metric((p@g["p"].T)*geom, ql[sl], gl, split, canonical=i%4096==0))
            target = ref[sl]
            top = target.argmax(1,keepdim=True)
            rank = 1+(p>p.gather(1,top)).sum(1)
            loss = -(target*p.clamp_min(1e-35).log()).sum(1)
            agreement = (u*g["u"][src[sl]]).sum(1)
            values = torch.stack((rank.float(),(rank==1).float(),loss,agreement),1)
            samples[tag].append(values.cpu())
        measure("observed",q["lex"][sl],q["u"][sl])
        for name, other in donors.items():
            for frame,route in ([("null","joint"),("visible","joint"),("whole","joint"),("wrong","joint"),
                                 ("null","skip"),("null","mlp")] if name=="source" else
                                [("null","joint"),("visible","joint"),("whole","joint")]):
                p,u,d = r.updated(q,other[sl],frame,route,"source",sl)
                if frame=="null":
                    raw2=(m+d)@r.proj
                    d0=(raw-raw2).norm(dim=1)/raw.norm(dim=1).clamp_min(1e-8)
                    d1=(F.normalize(raw2)-native_patch).norm(dim=1)
                    d2=(F.normalize((F.normalize(raw2)-r.white_mu)@r.white)-white).norm(dim=1)
                    for n,t in zip(("raw_projection_relative","normalized_patch_l2","white_patch_l2"),(d0,d1,d2),strict=True):
                        maximum[n]=max(maximum[n],float(t.max()))
                elif frame=="whole":
                    hidden=shared.model.change(m,other[sl],r.null,"null")
                    visible=shared.model.change(m,other[sl],r.null,"visible")
                    maximum["sum_of_parts"]=max(maximum["sum_of_parts"],float((hidden+visible-d).abs().max()))
                measure(name+"/"+frame+"/"+route,p,u)
            samples[name+"/message_distance"].append(torch.stack((
                (other[sl]-m).norm(dim=1),shared.model.coordinates(other[sl]-m,r.null).norm(dim=1),
                (direct[name][sl]*q["u"][sl]).sum(1)),1).cpu())
        if i%4096==0:
            print(split,i,maximum,flush=True)
    assert max(maximum.values()) < 3e-5, maximum
    arr={n:torch.cat(vals).numpy()[:,0] for n,vals in hist.items()}
    ci={}
    for group in donors:
        null=arr[f"{group}/null/joint"]
        visible=arr[f"{group}/visible/joint"]
        whole=arr[f"{group}/whole/joint"]
        ci[group+"/null_minus_original"]=data.base.ci(null,arr["observed"],ql.numpy())
        ci[group+"/visible_minus_null"]=data.base.ci(visible,null,ql.numpy())
        ci[group+"/interaction"]=data.base.ci(whole-visible,null-arr["observed"],ql.numpy())
    ci["source/mlp_minus_skip"]=data.base.ci(arr["source/null/mlp"],arr["source/null/skip"],ql.numpy())
    extra={"stat/"+n:torch.cat(v).numpy() for n,v in samples.items()}
    data.save("intervention",split,hist,ql,gl,idx,classes,coverage,meta,
              shared.sources(Path(__file__),Path(crossover.__file__)),
              {"diagnostic_only":True,"privileged_groups":list(donors),"columns":["source_top_rank","source_top1","cross_entropy","native_source_cosine"],
               "stat_means":{n:a.mean(0,dtype=np.float64).tolist() for n,a in extra.items()},"max_error":maximum,
               "paired_95ci":ci,"source_joined":len(ids),"multiple_sources":int((mask.sum(1)>1).sum()),
               "seconds":time.monotonic()-start,"b1_replay_error":err},extra)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--split",choices=data.SPLITS,required=True)
    run(parser.parse_args().split)

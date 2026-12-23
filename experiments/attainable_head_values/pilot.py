"""Test whether the true source's head direction is even attainable by reweighting the sketch patches."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.attainable_head_values import states
from experiments.query_cue_dependence import crossover

shared=states.shared
heads=states.heads
data=shared.data
model=states.model


@torch.inference_mode()
def run(split):
    data.setup()
    start=time.monotonic()
    q,g,ql,gl,paths,classes,coverage,idx,meta,err,cov=shared.prepare(split,"pilot")
    r=shared.Readout(meta)
    anchors,amean=states.bank(meta)
    qpaths=[paths["sketch"][j] for j in idx]
    qhead=heads.capture(r.reader,qpaths,True)
    ref,ids,_=data.source_photos(paths,g["p"])
    ref=ref[idx]
    labels=np.unique([p.split("/")[2] for p in paths["sketch"]],return_inverse=True)[1]
    perm,_=crossover.make_assignments(paths["sketch"],labels,0)
    donors={"source":ids[idx,0],"class_photo":ids[perm["class"][idx],0],"wrong_photo":ids[perm["other_class"][idx],0]}
    used=np.unique(np.concatenate(list(donors.values())))
    ph=heads.capture(r.reader,[paths["photo"][j] for j in used],True)
    owner={k:np.searchsorted(used,v) for k,v in donors.items()}
    hist,stats=defaultdict(list),defaultdict(list)
    evidence={"feature_replay":0.,"inside_reconstruction":0.,"fixed_across_positions":0.,"min_rank":64,"max_rank":0}
    att=r.reader.blocks[-1].attn;wn=r.words["source"]
    for i in range(0,len(ql),32):
        sl=slice(i,min(i+32,len(ql)))
        c,a,v=(qhead[n][sl].cuda() for n in ("c","a","v"))
        mass=a.sum(2,keepdim=True);location=a/mass
        current=heads.pooled(location,v);mean=v.mean(2)
        frame,rank=model.affine_frame(v);factor=model.bounded_operator(v,location)
        evidence["min_rank"]=min(evidence["min_rank"],int(rank.min()))
        evidence["max_rank"]=max(evidence["max_rank"],int(rank.max()))
        centered=v-mean.unsqueeze(2)
        leftover=centered-(centered@frame)@frame.transpose(2,3)
        evidence["fixed_across_positions"]=max(evidence["fixed_across_positions"],float(leftover.abs().max()))
        stats["affine_rank"].append(rank.numpy())
        cv,inv,ld=cov;nq=len(ql)
        lf=(-shared.gaussian.divergence(inv[:nq][sl],ld[:nq][sl],cv[nq:],ld[nq:])).exp()
        oldw=q["lex"][sl]@g["p"].T
        b=q["t"][sl]@g["h"].T
        oldv=q["v"][sl]@g["v"].T
        oldgeom=(b+oldv)/2
        def collect(n,score):
            hist[n].append(data.metric(score,ql[sl],gl,split,canonical=i%256==0))
        collect("observed",oldw*oldgeom*lf)
        def evaluate(name,value,pure):
            msg=F.linear((mass*value).flatten(1),att.out_proj.weight)
            u=heads.block.head(r.reader,c,msg)
            visc=F.normalize((F.normalize(msg@r.proj)-r.white_mu)@r.white)
            if name=="replay":
                e=max(float((u-q["u"][sl]).abs().max()),float((visc-q["v"][sl]).abs().max()))
                evidence["feature_replay"]=max(evidence["feature_replay"],e)
                return
            word=(q["lex"][sl].log()+50*((u-q["u"][sl])@wn.T)).softmax(1)
            w=word@g["p"].T
            vscore=visc@g["v"].T
            collect(name+"/both",w*((b+vscore)/2)*lf)
            collect(name+"/lex",w*oldgeom*lf)
            if pure:
                collect(name+"/visual",oldw*((b+vscore)/2)*lf)
                collect(name+"/image_only",vscore)
            rank1=1+(word>word.gather(1,ref[sl].argmax(1,keepdim=True))).sum(1)
            per=torch.stack(((visc*g["v"][donors["source"][sl]]).sum(1),(rank1==1).float()),1)
            stats["quality/"+name].append(per.cpu().numpy())
        evaluate("replay",current,False)
        weights=(30*(q["v"][sl]@r.a.T)).softmax(1)
        reference={"zero":torch.zeros_like(current),"seen_mean":anchors.mean(0).expand_as(current),
                   "seen_visual":(weights@anchors.flatten(1)).reshape_as(current)}
        for group,target in reference.items():
            for mode in ("outside","bounded","inside","wrong"):
                evaluate(group+"/"+mode,model.revised(current,target,frame,mode,factor),mode=="outside")
        for group,indices in owner.items():
            ix=indices[sl]
            pa,pv=(ph[n][ix].cuda() for n in ("a","v"))
            pmean=pv.mean(2)
            target=heads.pooled(pa/pa.sum(2,keepdim=True),pv)
            delta=target-current
            bounds=model.limits(v,current,target,frame)
            fake=model.limits(v,current,target,frame.roll(17,2))
            stats["bounds/"+group].append(torch.stack((*bounds,fake[0]),2).cpu().numpy())
            for mode in ("outside","inside","whole","wrong"):
                out=model.revised(current,target,frame,mode)
                evaluate(group+"/"+mode,out,group=="source" and mode in ("inside","outside"))
            # These two deviations sum exactly to the whole head difference at fixed sketch head mass.
            common=pmean-mean
            selective=(target-pmean)-(current-mean)
            e=float((common+selective-delta).abs().max())
            evidence["inside_reconstruction"]=max(evidence["inside_reconstruction"],e)
            evaluate(group+"/uniform_value",current+common,False)
            evaluate(group+"/selective_value",current+selective,False)
        if i%256==0:print(split,i,evidence,flush=True)
    assert max(evidence[k] for k in ("feature_replay","inside_reconstruction","fixed_across_positions"))<3e-5,evidence
    extra={n:np.concatenate(a) for n,a in stats.items()}
    measures={n:rows.mean(0,dtype=np.float64).tolist() for n,rows in extra.items() if n.startswith("quality/")}
    bounds={}
    for group in donors:
        x=extra["bounds/"+group].astype(np.float64)
        # Each query has equal weight. Inside each query, each head contributes its squared error.
        den=(x[:,:,2]**2).sum(1)
        bounds[group]={name:float(((x[:,:,k]**2).sum(1)/den).mean()) for name,k in
                      (("affine_irreducible_fraction",0),("simplex_lower_bound_fraction",1),("wrong_frame_fraction",3))}
    arr={n:torch.cat(vals).numpy()[:,0] for n,vals in hist.items()}
    ci={}
    for group in donors:
        for a,b in (("inside","outside"),("uniform_value","selective_value"),("outside","wrong")):
            ci[group+"/"+a+"_minus_"+b]=data.base.ci(arr[group+"/"+a+"/both"],arr[group+"/"+b+"/both"],ql.numpy())
    data.save("pilot",split,hist,ql,gl,idx,classes,coverage,meta,states.sources(Path(__file__),Path(crossover.__file__)),
              {"phase":"pilot","privileged_groups":list(donors),"evidence":evidence,"bounds":bounds,
               "quality_means":measures,"quality_columns":["patch_source_cosine","source_top1"],
               "paired_95ci":ci,"b1_replay_error":err,"seconds":time.monotonic()-start},extra)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--split",choices=data.SPLITS,required=True)
    run(parser.parse_args().split)

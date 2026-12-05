"""Use only fixed seen photos to calibrate lexical and visual dependence for an individual sketch."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch

from experiments.query_cue_dependence import study
from experiments.text_visual_fusion import encode,evaluate
from tf_sbir import cue_copula,single_noun


MODES=("raw_geometry","raw_visual","b1_visual")
ARMS=("within_vs_global","independent_vs_global","independent_vs_within")


def sources():
    return {**study.sources(),**{p.relative_to(study.ROOT).as_posix():encode.sha(p) for p in (Path(__file__),Path(cue_copula.__file__))}}


def signals(q,g,mode):
    word=q["b1_p" if mode=="b1_visual" else "p"]@g["p"].T
    v=q["v"]@g["v"].T
    if mode=="raw_geometry":v=.75*(q["b1_dual"]@g["h"].T)+.25*v
    return word,v


def select():
    files=[study.OUT/f"copula-pilot-{s}.json" for s in study.SPLITS[:2]]
    rec=[evaluate.read(f) for f in files];assert all(r["sources"]==sources() for r in rec)
    values={mode+"/"+k:np.mean([r["scores"][mode+"/"+k] for r in rec],axis=0).tolist() for mode in MODES for k in ARMS}
    chosen=[max([mode+"/"+k for k in ARMS],key=lambda n:tuple(values[n])) for mode in MODES]
    encode.write_json(study.OUT/"copula-shortlist.json",{"sources":sources(),"scores":values,
        "candidates":chosen,"inputs":[encode.sha(f) for f in files]});print(chosen,flush=True)


@torch.inference_mode()
def run(split,phase):
    start=time.monotonic();torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if split=="tuberlin":
        lock=evaluate.read(study.OUT/"decision.json");assert lock["copula_sources"]==sources() and phase=="full";sel=lock["copula_candidates"]
    elif phase=="full":
        lock=evaluate.read(study.OUT/"copula-shortlist.json");assert lock["sources"]==sources();sel=lock["candidates"]
    else:sel=None
    q,g,ql,gl,paths,classes,cov,idx,meta,err=study.prepare(split,phase,601,10)
    mem=torch.load(study.REF/"anchors.pt",weights_only=True,mmap=True)
    m=single_noun.NounMatch(study.ROOT/"baselines/text601_k8_sum",mem)
    anchor=m.read(mem["native"].cuda(),mem["patch"].cuda(),"photo",601,10)
    hist=defaultdict(list);rhos=defaultdict(list)
    mk,pk=(200,200) if split=="sketchy_2" else (0,100)
    for i in range(0,len(ql),64):
        sl=slice(i,i+64);qq={n:x[sl] for n,x in q.items()}
        for mode in MODES:
            w,v=signals(qq,g,mode);aw,av=signals(qq,anchor,mode)
            frame=cue_copula.calibration(aw,av,anchor["p"])
            lr=cue_copula.log_ratio(frame,w,v)
            for k in ("global","within","shuffled"):rhos[mode+"/"+k].append(frame[k].cpu())
            raw=w*v
            vals={"base":raw,"zero":cue_copula.apply(0.,raw),
                "within_vs_global":cue_copula.apply(lr["within"]-lr["global"],raw),
                "independent_vs_global":cue_copula.apply(-lr["global"],raw),
                "independent_vs_within":cue_copula.apply(-lr["within"],raw),
                "shuffled":cue_copula.apply(-lr["shuffled"],raw)}
            ns=list(vals) if sel is None else list(dict.fromkeys(["base","zero","shuffled","within_vs_global",
                *[n.split("/")[1] for n in sel if n.startswith(mode+"/")]]))
            for n in ns:
                x=vals[n].cpu()
                if phase=="full" and (n=="base" and mode=="raw_geometry" or split=="tuberlin" and mode+"/"+n==lock["primary"]):
                    values=evaluate.evaluate_batch(list(zip(x,ql[sl],strict=True)),gl,mk,pk)
                else:
                    values=evaluate.batched_metrics(x,ql[sl],gl,mk,pk)
                    if i%2048==0:
                        vf=evaluate.evaluate_batch([(x[0],ql[i])],gl,mk,pk);assert (vf[0]-values[0]).abs().max()<1e-6
                hist[mode+"/"+n].append(values)
        if i%4096==0:print(split,phase,i,flush=True)
    a={n:torch.cat(v).numpy() for n,v in hist.items()};r={n:torch.cat(v).numpy() for n,v in rhos.items()}
    file=study.OUT/f"copula-{phase}-{split}.npz"
    np.savez_compressed(file,**a,**{"rho_"+n:v for n,v in r.items()},query_index=idx,class_id=ql.numpy())
    scores={n:(v.mean(0,dtype=np.float64)*100).tolist() for n,v in a.items()}
    encode.write_json(file.with_suffix(".json"),{"sources":sources(),"phase":phase,"split":split,"scores":scores,
        "queries":len(ql),"photos":len(gl),"coverage":cov,"classes":classes,"bank":meta["bank_sha256"],"anchors":4096,
        "rho_medians":{n:float(np.median(v)) for n,v in r.items()},"npz_sha256":encode.sha(file),"seed":42,
        "hardware":torch.cuda.get_device_name(),"seconds":time.monotonic()-start})
    print(split,sorted([(round(v[0],3),n) for n,v in scores.items()],reverse=True)[:7],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shortlist",action="store_true");p.add_argument("--split",choices=study.SPLITS)
    p.add_argument("--phase",choices=("pilot","full"),default="pilot");a=p.parse_args()
    if a.shortlist:select()
    else:run(a.split,a.phase)

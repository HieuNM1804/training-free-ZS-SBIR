"""Identify which frozen score terms attenuate an independent visual improvement."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import torch

from experiments.query_domain_intervention import study

data, common, pilot = study.data, study.common, study.pilot
PLAN = ("Trace the reduction in visual AP gain as B1, the word multiplier and the covariance term "
        "are introduced. The endpoint is fixed. No subset of these diagnostics is selected.")


def sources():
    return {**study.sources(),**common.sources(Path(__file__))}


@torch.inference_mode()
def run(split,commit):
    data.setup()
    q,g,cov,ql,gl,ids,src,matrices,_,info = pilot.processed(split)
    n = len(ids)
    hist,results = defaultdict(list),{}
    arrays = dict(query_index=ids,class_id=ql.numpy(),source_id=src.cpu().numpy())
    for i in range(0,n,64):
        sl = slice(i,i+64)
        t,_,word,like = common.similarities(q,g,cov,sl)
        for name in ("observed","withheld"):
            y = matrices[name]
            v = y[:n][sl] @ y[n:].T
            for b,w,c in product((0,1),repeat=3):
                h = ((t+v)/2) if b else v
                if c:
                    h = h*like
                if w:
                    h = word*h
                values = data.metric(h,ql[sl],gl,split,canonical=i==0)
                diag = pilot.origin.rows(h,src[sl],ql[sl].cuda(),gl.cuda()).cpu()
                tag = name+f"_{b}{w}{c}"
                hist[tag].append(torch.cat((values,diag),1))
        if i%256==0:
            print("scored",i,flush=True)
    for key,rows in hist.items():
        z = arrays[key]=torch.cat(rows).numpy()
        results[key] = study.prior.summarize(z)
        print(key,results[key],flush=True)
    f = data.OUT/f"attenuation-{split}.npz"
    np.savez_compressed(f,**arrays)
    data.encode.write_json(f.with_suffix(".json"),dict(**info,seed=42,plan=PLAN,sources=sources(),branch=study.BRANCH,
        commit=commit,results=results,pilot=n,order=("text","word","covariance"),columns=("AP","P",*pilot.origin.SINGLES),
        npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args = p.parse_args()
    run(args.split,args.commit)

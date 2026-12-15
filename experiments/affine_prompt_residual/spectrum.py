"""Complementary B1 controls. No candidate choice or transfer."""

import sys
from pathlib import Path

import numpy as np
import torch

from experiments.affine_prompt_residual import study
from tf_sbir import prompt_rank_one as gram


data,old,ref = study.data,study.old,study.replay
PLAN = ("A common post-normalization shift is invisible to native word softmax but enters "
        "the B1 rank-four domain SVD as a rank-one update. Cross B1 subspace provenance "
        "and prompt-bank provenance, recomputing downstream common axis and whitening for "
        "each. With the original bank fixed, exchange only the empirical mean vs only "
        "the centered residual of the matrix used to estimate the subspace. H1: the "
        "original mean has >90% squared projection on the original four directions. H2: "
        "the mean swap changes more subspace energy than the residual swap. H3: changing "
        "the domain projector accounts for more than half of the signed change in B1 AP "
        "in magnitude and has the same sign, using both orders of replacement. "
        "No changes to the current full trial or transfer criterion. No extra text.")
OUT = data.OUT


@torch.inference_mode()
def run(s,commit):
    assert s in ref.SPLITS
    data.setup()
    tables,_,_,_,err,canonical = study.recover()
    x,y = canonical.double().cpu(),tables[2].float().double().cpu()
    pairs = gram.factorizations(x,y)
    stats = gram.controls(pairs)
    print("spectrum",stats["powers"].tolist(),stats["overlap"][0].tolist(),flush=True)
    models = [ref.geo.rebuild(*v) for v in (x,y)]
    q,g,ql,gl,paths,classes,coverage = data.evaluate.load_split(old.cache,s)
    src = old.study.original.pilot.origin.previous.original.match(paths,ql,gl).cuda()
    arrays = {k:v.numpy() for k,v in stats.items()}
    arrays.update(query_index=np.arange(len(ql)),class_id=ql.numpy(),source_id=src.cpu().numpy())
    query = data.base.historical()
    names = q["native"]
    inputs = []
    errors = []
    for i,spec in enumerate(pairs):
        original = models[int(i in (1,3,5))]
        b1 = gram.rebuild(spec,original,"cuda")
        z = query(b1,names,601,30.)
        if i in (0,1):
            error = max(ref.geo.check_legacy(original,b1))
            assert error<1e-6
            errors.append(error)
        inputs.append(z)
    z = torch.stack(inputs)
    arrays["query_cos"] = torch.einsum("iqd,jqd->qij",z,z).cpu().numpy()
    results = {}
    for k,embedding in zip(gram.KEYS,inputs,strict=True):
        hist = []
        for i in range(0,len(ql),64):
            sl = slice(i,i+64)
            scores = embedding[sl]@g["native"].T
            diag = old.study.original.pilot.origin.rows(scores,src[sl],ql[sl].cuda(),gl.cuda()).cpu()
            ap = data.metric(scores.cpu(),ql[sl],gl,s,canonical=i%4096==0)
            hist.append(torch.cat((ap,diag),1))
        v = arrays[k] = torch.cat(hist).numpy()
        r = results[k] = dict(**old.study.original.summarize(v),win=float(v[:,5].mean(dtype=float)))
        print(s,k,r,flush=True)
    f = OUT/f"spectrum-{s}.npz"
    np.savez_compressed(f,**arrays)
    files = (Path(__file__),Path(gram.__file__))
    code = {**study.sources(),**{p.relative_to(data.ROOT).as_posix():study.study.sha(p) for p in files}}
    study.study.write(f.with_suffix(".json"),dict(commit=commit,branch="research/affine-prompt-residual",plan=PLAN,
          split=s,classes=classes,coverage=coverage,queries=len(ql),photos=len(gl),seed=42,errors=errors,
          sources=code,keys=gram.KEYS,device=torch.cuda.get_device_name(),endpoint_error=err,
          text=study.study.sha(study.PREVIOUS/"results/text.json"),results=results,npz_sha256=study.study.sha(f)))
    print("ready",s,f.stat().st_size,flush=True)


if __name__=="__main__":
    run(*sys.argv[1:])

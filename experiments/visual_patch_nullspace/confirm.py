"""Lock the full-Sketchy choice and verify every original benchmark query with KD-SBIR."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.visual_patch_nullspace import common as shared, study, transfer_covariance as transfer

data=shared.data


def sources():
    return {**study.sources(), **transfer.sources(), **shared.sources(Path(__file__))}


def freeze():
    file=data.OUT/"decision.json"
    if file.exists():
        raise FileExistsError(file)
    pilot=data.evaluate.read(data.OUT/"shortlist.json")
    files=[data.OUT/f"full-{s}.json" for s in data.SPLITS]
    runs=[data.evaluate.read(f) for f in files]
    assert all(r["sources"]==study.sources()==pilot["sources"] for r in runs)
    names=list(pilot["choices"].values())
    results={n:[r["scores"][n] for r in runs] for n in names}
    qualified=[n for n,v in results.items() if min(x[0] for x in v)>=75]
    primary=max(qualified or names,key=lambda n:tuple(np.mean(results[n],axis=0)))
    side,donor,route,_=primary.split("/")
    tags={"base",primary,*(f"{s}/{donor}/{route}/null" for s in study.SIDES),
          *(f"{side}/{donor}/{r}/null" for r in study.ROUTES),f"{side}/{donor}/{route}/wrong"}
    data.encode.write_json(file,{"seed":42,"sources":sources(),"primary":primary,"pilot_primary":pilot["primary"],
      "eligible":qualified,"transfer_eligible":bool(qualified),"shortlisted":results,"tested_controls":sorted(tags),
      "additional_controls":["native_image","corrected_native_image","B1_dual","patch_image","no_density"],
      "inputs":[data.encode.sha(f) for f in files],"bank":runs[0]["bank"],"checkpoint":shared.context.capture.CHECKPOINT_SHA,
      "readout":"B1 geometry k=601 beta=30; lexical B1 k=601 beta=10; Gaussian KL on fixed 16+16 axes.",
      "public_vocabulary":"601 Open Images; a drawing of a {t}. / a photo of the {t}.",
      "order":"Written after the two full Sketchy results, before TU-Berlin ranking.",
      "evaluator":{"sketchy_1":[0,100],"sketchy_2":[200,200],"tuberlin":[0,100]}})
    print(primary,qualified,data.encode.sha(file),flush=True)


@torch.inference_mode()
def confirm(split, sha):
    data.setup()
    start=time.monotonic()
    file=data.OUT/"decision.json"
    assert data.encode.sha(file)==sha
    lock=data.evaluate.read(file)
    assert lock["sources"]==sources()
    if split=="tuberlin":
        assert lock["transfer_eligible"]
        for s in data.SPLITS:
            v=data.evaluate.read(data.OUT/f"canonical-{s}.json")
            assert v["decision_sha256"]==sha and max(v["per_query_error"].values())<1e-6
    q,g,ql,gl,paths,cls,coverage,idx,meta,err,cov=shared.prepare(split,"full",density=split!="tuberlin")
    assert meta["bank_sha256"]==lock["bank"]
    if split=="tuberlin":
        cov=transfer.load_archive(paths["sketch"]+paths["photo"],split,lock["bank"])
    reader=shared.Readout(meta)
    primary=lock["primary"]
    side,donor,route,frame=primary.split("/")
    tags=[n for n in lock["tested_controls"] if n!="base"]
    key=(donor,route,frame)
    pq,uq,qr=study.tables(q,"source",tags,reader,{key} if side in ("query","both") else set())
    pg,ug,gr=study.tables(g,"target",tags,reader,{key} if side in ("photo","both") else set())
    # Independently construct the complementary projection using the other 512 axes.
    complement_error=0.
    for x,role,probs in ((q,"source",pq),(g,"target",pg)):
        if key not in probs:continue
        sl=slice(0,64);m=x["m"][sl];t=reader.anchor(donor,m,x["v"][sl])-m
        alternate=t-shared.model.coordinates(t,reader.visible)
        image=shared.model.output(reader.reader,x["c"][sl],m,alternate,route)
        change=100*((image-x["u"][sl])@reader.words[role].T)
        other=(x["lex"][sl].log()+(.5 if role=="source" else 1.)*change).softmax(1)
        complement_error=max(complement_error,float((other-probs[key][sl]).abs().max()))
    assert complement_error<3e-5,complement_error
    scores=defaultdict(list)
    for i in range(0,len(ql),64):
        sl=slice(i,min(i+64,len(ql)))
        plain,geom=shared.base_scores(q,g,cov,sl,len(ql))
        base=q["lex"][sl]@g["lex"].T
        mats={"base":base*geom}
        for n in tags:
            which,*settings=n.split("/");k=tuple(settings)
            left=pq[k] if which in ("query","both") else q["lex"]
            right=pg[k] if which in ("photo","both") else g["lex"]
            w=left[sl]@right.T
            mats[n]=w*geom
            if n==primary:
                mats["no_density"]=w*plain
        x=uq[key] if side in ("query","both") else q["u"]
        y=ug[key] if side in ("photo","both") else g["u"]
        if split=="tuberlin":
            mats.update({"native_image":q["u"][sl]@g["u"].T,"corrected_native_image":x[sl]@y.T,
              "B1_dual":q["t"][sl]@g["h"].T,"patch_image":q["v"][sl]@g["v"].T})
        for n,s in mats.items():
            if split!="tuberlin" and n not in ("base",primary):
                continue
            scores[n].append(data.evaluate.evaluate_batch(list(zip(s.cpu(),ql[sl],strict=True)),gl,*lock["evaluator"][split]))
        if i%4096==0:print(split,i,flush=True)
    errors={}
    if split in data.SPLITS:
        with np.load(data.OUT/f"full-{split}.npz",allow_pickle=False) as orig:
            np.testing.assert_array_equal(orig["query_index"],idx)
            for n,values in scores.items():
                errors[n]=float(np.abs(torch.cat(values).numpy()-orig[n]).max())
    a={n:torch.cat(v).numpy()[:,0] for n,v in scores.items()}
    ci={n:data.base.ci(a[primary],v,ql.numpy()) for n,v in a.items() if n!=primary}
    data.save("canonical",split,scores,ql,gl,idx,cls,coverage,meta,sources(),{"decision_sha256":sha,"primary":primary,
              "transfer_eligible":lock["transfer_eligible"],"per_query_error":errors,"alternate_null_probability_error":complement_error,
              "paired_95ci":ci,"query_invariance":qr,"photo_invariance":gr,"b1_replay_error":err,"seconds":time.monotonic()-start})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--freeze",action="store_true");parser.add_argument("--split",choices=(*data.SPLITS,"tuberlin"))
    parser.add_argument("--lock")
    args=parser.parse_args()
    if args.freeze:freeze()
    else:confirm(args.split,args.lock)

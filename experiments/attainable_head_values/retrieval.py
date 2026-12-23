"""Score a photo against directions its sketch cannot reproduce by altering spatial attention."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch

from experiments.attainable_head_values import capture
from tf_sbir import head_affine_distance as model

states=capture.states
shared=states.shared
data=shared.data
KINDS=("outside","inside","point","wrong")
DIRS=("sketch","photo","symmetric")
READS=("replace","likelihood")


def sources():
    return {**capture.sources(),**states.sources(Path(__file__),Path(model.__file__))}


def load_fields(paths,through):
    pos={p:j for j,p in enumerate(paths)}
    assert len(pos)==len(paths)
    t=torch.empty((len(paths),12,64))
    u=torch.empty((len(paths),12,2080),dtype=torch.float16)
    seen=set();sig=capture.sources()
    for n in range(through):
        raw=data.evaluate.read(data.base.CACHE/f"chunk-{n:04}.json")
        if not any(p in pos for p in raw):continue
        pack=torch.load(capture.DEST/f"{n:04}.pt",mmap=True,weights_only=True)
        rows=[raw[k] for k in pack["ids"]]
        assert pack["signature"]==(data.encode.rows_digest(rows),sig)
        pairs=[(j,pos[p]) for j,p in enumerate(rows) if p in pos]
        src,dst=map(list,zip(*pairs))
        assert seen.isdisjoint(dst);seen.update(dst)
        t[dst]=pack["point"][src];u[dst]=pack["normal"][src]
    assert len(seen)==len(paths)
    return t,u


def maps(field,ref,kind):
    t,a=field
    coeff,bias=None,None
    for i in range(0,len(t),96):
        sl=slice(i,i+96)
        c,b=ref.coefficients(t[sl].cuda(),a[sl].cuda(),kind)
        if coeff is None:
            coeff=torch.empty((len(t),c.shape[1]),device=c.device);bias=torch.empty(len(t),device=c.device)
        coeff[sl]=c;bias[sl]=b
    return coeff,bias


def points(f,ref):
    t=f[0]
    out=None
    for i in range(0,len(t),128):
        phi=ref.point(t[i:i+128].cuda())
        if out is None:out=torch.empty((len(t),phi.shape[1]),device=phi.device)
        out[i:i+128]=phi
    return out


def select():
    files=[data.OUT/f"distance-pilot-{s}.json" for s in data.SPLITS]
    runs=[data.evaluate.read(f) for f in files]
    assert all(r["sources"]==sources() for r in runs)
    means={n:np.mean([r["scores"][n] for r in runs],axis=0).tolist() for n in runs[0]["scores"]}
    chosen={k:max((n for n in means if n.startswith(k+"/") and n.rsplit("/",1)[1] in READS),
                  key=lambda n:tuple(means[n])) for k in ("outside","inside","point")}
    primary=max((chosen["outside"],chosen["inside"]),key=lambda n:tuple(means[n]))
    data.encode.write_json(data.OUT/"distance-shortlist.json",{"sources":sources(),"selected":chosen,"primary":primary,
                     "means":means,"inputs":[data.encode.sha(f) for f in files]})
    print(chosen,primary,flush=True)


@torch.inference_mode()
def run(split,phase):
    data.setup();start=time.monotonic()
    q,g,ql,gl,paths,cls,coverage,idx,meta,err,cov=shared.prepare(split,phase)
    through=data.evaluate.read(data.base.CACHE/split/"ready.json")["through_chunk"]
    qf=load_fields([paths["sketch"][j] for j in idx],through)
    gf=load_fields(paths["photo"],through)
    anchor,_=states.bank(meta)
    ref=model.Reference(anchor)
    qpoint,gpoint=points(qf,ref),points(gf,ref)
    planned=None;primary=None
    if phase=="full":
        lock=data.evaluate.read(data.OUT/"distance-shortlist.json")
        assert lock["sources"]==sources()
        primary=lock["primary"]
        direction,read=primary.split("/")[1:]
        planned=set(lock["selected"].values())
        planned.update(k+"/"+direction+"/"+r for k in KINDS for r in (read,"image"))
        planned.update(primary.split("/")[0]+"/"+d+"/"+read for d in DIRS)
    hist=defaultdict(list);verified=0.;min_distance=1e6
    for kind in KINDS:
        cq,bq=maps(qf,ref,kind)
        cg,bg=maps(gf,ref,kind)
        direct=ref.direct(qf[0][:4].cuda(),qf[1][:4].cuda(),gf[0][:8].cuda(),kind)
        reversed_=ref.direct(gf[0][:8].cuda(),gf[1][:8].cuda(),qf[0][:4].cuda(),kind).T
        verified=max(verified,float((cq[:4]@gpoint[:8].T+bq[:4,None]-direct).abs().max()),
                     float((qpoint[:4]@cg[:8].T+bg[None,:8]-reversed_).abs().max()))
        assert verified<2e-4,verified
        for i in range(0,len(ql),64):
            sl=slice(i,min(i+64,len(ql)))
            d1=cq[sl]@gpoint.T+bq[sl,None]
            d2=qpoint[sl]@cg.T+bg[None,:]
            min_distance=min(min_distance,float(d1.min()),float(d2.min()))
            assert min_distance>-.01,min_distance
            ds={"sketch":d1.clamp_min(0),"photo":d2.clamp_min(0),"symmetric":.5*(d1.clamp_min(0)+d2.clamp_min(0))}
            w=q["lex"][sl]@g["p"].T
            b=q["t"][sl]@g["h"].T
            v=q["v"][sl]@g["v"].T
            cv,iv,ld=cov;nq=len(ql)
            like=(-shared.gaussian.divergence(iv[:nq][sl],ld[:nq][sl],cv[nq:],ld[nq:])).exp()
            base=w*((b+v)/2)*like
            def put(tag,sv):
                hist[tag].append(data.metric(sv,ql[sl],gl,split,canonical=i%4096==0))
            if kind==KINDS[0]:
                put("base",base);put("image_patch",v)
            for directn,d in ds.items():
                score=model.cosine_scale(d)
                for read,x in (("replace",w*((b+score)/2)*like),("likelihood",base*(-d).exp()),("image",score)):
                    tag=kind+"/"+directn+"/"+read
                    if planned is None or tag in planned:put(tag,x)
        del cq,cg,bq,bg
        print(split,phase,kind,round(time.monotonic()-start,1),flush=True)
    ci={}
    if primary:
        a={n:torch.cat(v).numpy()[:,0] for n,v in hist.items()}
        remainder=primary.split("/",1)[1]
        for n in ("base","point/"+remainder,"wrong/"+remainder):
            ci[n]=data.base.ci(a[primary],a[n],ql.numpy())
    data.save("distance-"+phase,split,hist,ql,gl,idx,cls,coverage,meta,sources(),{"phase":phase,"primary":primary,
             "paired_95ci":ci,"explicit_distance_error":verified,"minimum_distance":min_distance,
             "seconds":time.monotonic()-start,"b1_replay_error":err})


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--split",choices=data.SPLITS)
    parser.add_argument("--phase",choices=("pilot","full"),default="pilot");parser.add_argument("--shortlist",action="store_true")
    args=parser.parse_args()
    if args.shortlist:select()
    else:run(args.split,args.phase)

"""Can word-conditioned layout replace a direct comparison in fixed coordinates?"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.word_layout_evidence import capture
from experiments.patch_relation_geometry import cross
from experiments.relation_origin import study as geom
from experiments.paired_domain_geometry import probe

data, model, CACHE = capture.data, capture.model, capture.CACHE
PRIMARY = "directed"


def sources():
    return {**capture.sources(), **geom.sources(), **cross.sources(),
            **geom.previous.original.capture.common.sources(Path(__file__),Path(probe.__file__))}


def load(paths, split):
    first = data.evaluate.read(CACHE/"seen/ready.json")["through_chunk"]
    end = data.evaluate.read(CACHE/split/"ready.json")["through_chunk"]
    locations = {path:i for i,path in enumerate(paths)}
    assert len(locations)==len(paths)
    seen = set()
    z = torch.empty(len(paths),601,6,device="cuda")
    code = capture.sources()
    for n in range(first,end):
        names = data.evaluate.read(CACHE / f"chunk-{n:04}.json")
        pairs = [(j,locations[p]) for j,p in enumerate(names) if p in locations]
        if not pairs:
            continue
        part = torch.load(capture.DEST/f"{n:04}.pt",mmap=True,weights_only=True)
        assert part["signature"]==(data.encode.rows_digest(names),code)
        src,dst = map(list,zip(*pairs))
        assert seen.isdisjoint(dst)
        seen.update(dst)
        z[dst] = part["fields"][src].cuda()
    assert len(seen)==len(paths)
    return z


def arms(a,b,x,y):
    q = [model.conditional(a,x[:,:,i]) for i in range(6)]
    g = [model.conditional(b,y[:,:,i]) for i in range(6)]
    yield "base",a,b
    yield PRIMARY,q[0],g[1]
    yield "reverse",q[1],g[0]
    yield "early",q[0],g[0]
    yield "deep",q[1],g[1]
    yield "sketch",q[0],b
    yield "photo",a,g[1]
    yield "share",q[2],g[1]
    yield "misregistered",q[3],g[4]
    yield "wrong_word",model.conditional(a,x[:,:,0].roll(301,1)),model.conditional(b,y[:,:,1].roll(301,1))


@torch.inference_mode()
def run(split,commit):
    data.setup()
    q,g,cv,src,ql,gl,paths,cls,coverage,ix,meta,err,replay = cross.inputs(split)
    n = len(ql)
    idx = probe.pilot(paths["sketch"])
    evidence = load(paths["sketch"]+paths["photo"],split)
    # Geometry and the original logits stay fixed. No average over images enters any score.
    geometry = []
    for i in range(0,len(idx),64):
        t,v,_,like = cross.common.similarities(q,g,cv,idx[i:i+64])
        geometry.append(((t+v)/2)*like)
    geometry = torch.cat(geometry)
    y = gl.cuda()
    labels = ql.cuda()
    fields = dict(query_index=idx,class_id=ql[idx].numpy(),source_id=src[idx].cpu().numpy(),all_classes=ql.numpy())
    results = {}
    for tag,a,b in arms(q["lex"],g["lex"],evidence[:n],evidence[n:]):
        matrix = (a[idx]@b.T)*geometry
        assert torch.isfinite(matrix).all() and matrix.abs().max()<=1+1e-6
        measures = torch.cat([data.metric(matrix[i:i+64],ql[idx[i:i+64]],gl,split,canonical=i==0)
                              for i in range(0,len(idx),64)])
        diag = geom.rows(matrix,src[idx],labels[idx],y)
        # Source vs other same-category, and that category vs all other categories.
        # This diagnostic uses all queries, evaluated only after computing their two probability vectors.
        contrasts = geom.contrasts(a,b,src,labels,y)
        fields[tag] = measures.numpy()
        fields[tag+"_diag"] = diag.cpu().numpy()
        fields[tag+"_words"] = contrasts.cpu().numpy()
        results[tag] = dict(metrics=geom.avg(100*measures.double()),word_margins=geom.avg(contrasts),
            source_hits=int((diag[:,-2]<11).sum()),changed=[float((a.argmax(1)!=q["lex"].argmax(1)).float().mean()),
            float((b.argmax(1)!=g["lex"].argmax(1)).float().mean())])
        print(tag,results[tag]["metrics"],results[tag]["word_margins"],results[tag]["source_hits"],flush=True)
    file=data.OUT/f"pilot-{split}.npz"
    np.savez_compressed(file,**fields)
    data.encode.write_json(file.with_suffix(".json"),dict(split=split,classes=cls,coverage=coverage,
        sources=sources(),results=results,bank=meta["bank_sha256"],queries=len(idx),photos=len(gl),total=n,
        replay=replay,b1_error=err,columns=geom.SINGLES,primary=PRIMARY,device=torch.cuda.get_device_name(),
        branch=capture.BRANCH,commit=commit,seed=42,npz_sha256=data.encode.sha(file),
        progression="Test the directed arm on all queries if its mean mAP beats baseline, reverse and both negative controls on the two pilots."))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)

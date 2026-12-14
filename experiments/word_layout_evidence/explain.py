"""Separate concentration from word identity on all rows, then replay equivalent rankings."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.word_layout_evidence import study
from tf_sbir import lexical_score_attribution as parts

data, cross, geom = study.data, study.cross, study.geom


def sources():
    return {**study.sources(), **geom.previous.original.capture.common.sources(Path(__file__),Path(parts.__file__))}


@torch.inference_mode()
def run(split, commit):
    data.setup()
    path=data.OUT/f"pilot-{split}.json"
    record=data.evaluate.read(path)
    assert record["sources"]==study.sources() and data.encode.sha(path.with_suffix(".npz"))==record["npz_sha256"]
    q,g,cv,src,ql,gl,paths,cls,coverage,ix,meta,err,replay = cross.inputs(split)
    n = len(ql)
    idx = study.probe.pilot(paths["sketch"])
    evidence = study.load(paths["sketch"]+paths["photo"],split)
    arms=study.arms(q["lex"],g["lex"],evidence[:n],evidence[n:])
    _,a,b=next(arms)
    name,x,y=next(arms)
    assert name==study.PRIMARY
    qa=parts.mix(a.double(),x.double())
    gb=parts.mix(b.double(),y.double())
    labels,gallery=ql.cuda(),gl.cuda()
    table=torch.stack([geom.contrasts(qa[i%4],gb[i//4],src,labels,gallery) for i in range(16)],1)
    effects=parts.decompose(table)
    error=float((effects.sum(1)-table[:,15]+table[:,0]).abs().max())
    assert error<1e-9
    qratio=qa[3].norm(dim=1)/qa[0].norm(dim=1)
    gr=gb[3].norm(dim=1)/gb[0].norm(dim=1)
    assert (table[:,1]-qratio[:,None]*table[:,0]).abs().max()<1e-8
    outputs=dict(query_index=idx,source_id=src.cpu().numpy(),all_classes=ql.numpy(),
                 gallery_classes=gl.numpy(),effects=effects.cpu().numpy(),cases=table.cpu().numpy(),
                 query_norm=qratio.cpu().numpy(),gallery_norm=gr.cpu().numpy())
    # Only three of the four factors can change an exact ranking. Replay all
    # eight genuinely different cases, plus two scale checks.
    geometry=[]
    for i in range(0,len(idx),64):
        t,v,_,like=cross.common.similarities(q,g,cv,idx[i:i+64])
        geometry.append(((t+v)/2)*like)
    geometry=torch.cat(geometry)
    results={}
    for mask in (*range(0,16,2),1,15):
        matrix=(qa[mask%4][idx].float()@gb[mask//4].float().T)*geometry
        assert torch.isfinite(matrix).all() and matrix.abs().max()<=1+1e-6
        score=torch.cat([data.metric(matrix[i:i+64],ql[idx[i:i+64]],gl,split,canonical=i==0)
                         for i in range(0,len(idx),64)])
        outputs[f"rank{mask}"]=score.numpy()
        results[str(mask)]=geom.avg(100*score.double())
        print(mask,results[str(mask)],flush=True)
    with np.load(path.with_suffix(".npz")) as old:
        np.testing.assert_array_equal(idx,old["query_index"])
        for code,arm in ((0,"base"),(15,study.PRIMARY)):
            np.testing.assert_allclose(outputs["cases"][:,code],old[arm+"_words"],atol=1e-7)
            np.testing.assert_allclose(outputs[f"rank{code}"].mean(0,dtype=float),old[arm].mean(0,dtype=float),atol=1e-5)
    file=data.OUT/f"shapley-{split}.npz"
    np.savez_compressed(file,**outputs)
    data.encode.write_json(file.with_suffix(".json"),dict(split=split,classes=cls,coverage=coverage,sources=sources(),
        results=results,bank=meta["bank_sha256"],queries=len(idx),photos=len(gl),total=n,replay=replay,b1_error=err,
        axes=parts.AXES,error=error,effects=geom.avg(effects),seed=42,branch=study.capture.BRANCH,
        device=torch.cuda.get_device_name(),commit=commit,reference=data.encode.sha(path),
        npz_sha256=data.encode.sha(file),label_diagnostic=True))
    print("Attribution",geom.avg(effects),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)

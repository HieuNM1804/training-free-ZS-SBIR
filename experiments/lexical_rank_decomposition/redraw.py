"""Do new lexical failures and their top-ranked false explanations repeat on independent drawings?"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.lexical_rank_decomposition import study
from experiments.paired_domain_geometry import study as paired

data,cross=study.data,study.cross
NAMES=("new_miss","miss","same_false_category","same_false_file","same_false_word","same_true_word",
       "same_query_word","query_support_false","query_support_true","same_new_failure_category",
       "same_new_failure_word","same_new_failure_file","same_lexical_preference","same_geometry_miss")


def sources():
    return {**study.sources(),**paired.capture.common.sources(Path(__file__),Path(paired.__file__))}


def diagnose(a,b,rows,src,labels,gallery,k):
    # rows, candidate IDs and words are obtained separately per query. Only
    # aggregate indicators from those fixed outcomes on other drawings.
    base=rows[:,0,0]>=k
    miss=rows[:,7,0]>=k
    new=miss&~base
    good,bad=rows[:,7,2],rows[:,7,4]
    category=gallery[bad]
    wbad=(a*b[bad]).argmax(1)
    wgood=(a*b[good]).argmax(1)
    guess=a.argmax(1)
    attrs=torch.stack([base,miss,new,category,bad,wbad,wgood,guess,good],1)
    count,means=[],[]
    for i in range(0,len(a),192):
        sl=slice(i,i+192)
        same=lambda x: x[sl,None]==x[None]
        source=same(src)
        eye=torch.arange(i,min(i+192,len(a)),device=a.device)[:,None]==torch.arange(len(a),device=a.device)[None]
        groups=torch.stack([source&~eye,same(labels)&~source,~same(labels)],2).double()
        size=groups.sum(1)
        count.append(size)
        mask=(groups/size[:,None,:].clamp_min(1)).transpose(1,2)
        # A witness w is the largest term in the probability overlap of
        # that sketch with its own best positive or highest-scoring negative.
        # The last diagnostic recomputes only the already-defined lexical
        # score on the fixed files chosen by the reference sketch.
        delta=(b[bad[sl]]-b[good[sl]])@a.T
        expand=lambda x:x[None].expand(len(size),-1)
        tests=[expand(new),expand(miss),same(category),same(bad),same(wbad),same(wgood),same(guess),
               a.T[wbad[sl]],a.T[wgood[sl]],same(category)&new[None],same(wbad)&new[None],same(bad)&new[None],
               (delta>0).float()+.5*(delta==0).float(),expand(base)]
        means.append(torch.stack([(mask@v.double().unsqueeze(2)).squeeze(2) for v in tests],2))
    return attrs.cpu().numpy(),torch.cat(count).cpu().numpy(),torch.cat(means).cpu().numpy()


@torch.inference_mode()
def run(split,commit):
    data.setup()
    file=data.OUT/f"factors-{split}.json"
    info=data.evaluate.read(file)
    assert info["sources"]==study.sources() and data.encode.sha(file.with_suffix(".npz"))==info["npz_sha256"]
    q,g,cov,src,ql,gl,paths,classes,coverage,idx,meta,err,replay=cross.inputs(split)
    fields=dict(query_index=idx,class_id=ql.numpy(),source_id=src.cpu().numpy())
    w=data.word_banks()
    qa=(100*(q["u"]@w["source"].T)).softmax(1)
    ga=(100*(g["u"]@w["target"].T)).softmax(1)
    report={}
    with np.load(file.with_suffix(".npz")) as archive:
        for name,a,b in (("plain",qa,ga),("local",q["lex"],g["lex"])):
            rows=torch.from_numpy(archive[name+"_ranks"]).cuda().long()
            ids,count,result=diagnose(a,b,rows,src,ql.cuda(),gl.cuda(),info["k"])
            keep=(ids[:,2]>0)&(count[:,0]>0)
            report[name]=dict(eligible=int(keep.sum()),means=result[keep].mean(0).tolist())
            fields[name+"_attr"]=ids
            fields[name+"_average"]=result
            fields["counts"]=count.astype(np.int32)
            print(name,report[name]["eligible"],np.round(result[keep].mean(0),4),flush=True)
    out=data.OUT/f"redraw-{split}.npz"
    np.savez_compressed(out,**fields)
    data.encode.write_json(out.with_suffix(".json"),dict(split=split,classes=classes,coverage=coverage,
        seed=42,device=torch.cuda.get_device_name(),columns=NAMES,results=report,queries=len(ql),photos=len(gl),
        k=info["k"],bank=meta["bank_sha256"],replay=replay,b1_error=err,commit=commit,branch=study.BRANCH,
        sources=sources(),reference=data.encode.sha(file),npz_sha256=data.encode.sha(out),label_diagnostic=True,
        groups=("other_drawing","other_source_same_category","different_category"),
        attrs=("geometry_miss","miss","new","false_class","false_file","false_word","true_word","query_word","true_file")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)

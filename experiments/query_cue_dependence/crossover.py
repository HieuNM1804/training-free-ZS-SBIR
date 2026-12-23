"""Factorial label-only diagnosis: repeatable marginal-preserving swaps at fixed instance or class."""

import argparse
from collections import Counter,defaultdict
import hashlib
from pathlib import Path
import re
import time

import numpy as np
import torch

from experiments.query_cue_dependence import study
from experiments.text_visual_fusion import encode,evaluate


def make_assignments(paths,labels,rep):
    source=[(Path(p).parent.name,re.sub(r"-[0-9]+$","",Path(p).stem)) for p in paths]
    groups=defaultdict(list)
    for i,k in enumerate(source):groups[k].append(i)
    h=lambda i:hashlib.sha256((f"crossover-42-{rep}/"+paths[i]).encode()).digest()
    self_perm=np.arange(len(paths))
    same=self_perm.copy();other=self_perm.copy();alien=self_perm.copy()
    by_class=defaultdict(list)
    for (c,obj),ids in groups.items():
        if len(ids)<2:continue
        ordered=np.asarray(sorted(ids,key=h))
        same[ordered]=np.roll(ordered,1)
        by_class[c].append(ordered)
    class_blocks=[]
    for name,blocks in by_class.items():
        blocks.sort(key=lambda a:h(int(a[0])))
        shift=max(map(len,blocks))
        indices=np.concatenate(blocks)
        assert 2*shift<=len(indices)
        other[indices]=np.roll(indices,shift)
        class_blocks.append(indices)
    class_blocks.sort(key=lambda a:h(int(a[0])))
    indices=np.concatenate(class_blocks)
    m=max(map(len,class_blocks));assert 2*m<=len(indices)
    alien[indices]=np.roll(indices,m)
    for p in (same,other,alien):
        assert np.array_equal(np.sort(p),self_perm)
    active=same!=self_perm
    assert np.array_equal(other!=self_perm,active) and np.array_equal(alien!=self_perm,active)
    assert (labels[same]==labels).all() and (labels[other]==labels).all() and (labels[alien[active]]!=labels[active]).all()
    for i in np.flatnonzero(active):
        assert source[same[i]]==source[i] and source[other[i]]!=source[i]
    return {"instance":same,"class":other,"other_class":alien},source


@torch.inference_mode()
def run(split):
    assert split in study.SPLITS[:2]
    start=time.monotonic();torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    q,g,ql,gl,paths,classes,cov,idx,meta,err=study.prepare(split,"full",601,10)
    perms={};labels=ql.numpy()
    for rep in range(4):
        pp,source=make_assignments(paths["sketch"],labels,rep)
        for typ,v in pp.items():
            if typ!="other_class" or rep==0:perms[f"{typ}_{rep}"]=v
    gallery_src={(Path(p).parent.name,Path(p).stem) for p in paths["photo"]}
    paired_src=sum(s in gallery_src for s in source)
    mk,pk=(200,200) if split=="sketchy_2" else (0,100)
    hist=defaultdict(list)
    for i in range(0,len(ql),64):
        sl=slice(i,i+64)
        word=q["p"][sl]@g["p"].T
        b=q["b1_dual"][sl]@g["h"].T
        v=q["v"][sl]@g["v"].T
        geom=.75*b+.25*v
        mats={"actual":word*geom,"word_only":word,"word_times_text":word*b,"word_times_visual":word*v}
        for tag,perm in perms.items():
            p=q["p"][perm[sl]]@g["p"].T
            mats[tag]=p*geom
            if tag in ("instance_0","class_0"):
                mats[tag+"/text"]=p*b;mats[tag+"/visual"]=p*v;mats[tag+"/word_only"]=p
        for n,x in mats.items():
            sim=x.cpu()
            if n=="actual":
                val=evaluate.evaluate_batch(list(zip(sim,ql[sl],strict=True)),gl,mk,pk)
            else:
                val=evaluate.batched_metrics(sim,ql[sl],gl,mk,pk)
                if i%2048==0:
                    ck=evaluate.evaluate_batch([(sim[0],ql[i])],gl,mk,pk);assert (ck[0]-val[0]).abs().max()<1e-6
            hist[n].append(val)
        if i%4096==0:print(split,i,flush=True)
    a={n:torch.cat(x).numpy() for n,x in hist.items()}
    margins={}
    for n in ("instance_0","class_0"):
        diff=np.abs(a[n+"/word_only"]-a["word_only"][perms[n]])
        margins[n]=[float(diff.mean()),float(diff.max())]
        assert diff.mean()<1e-5
    summary={}
    for typ in ("instance","class"):
        vals=np.stack([a[f"{typ}_{r}"] for r in range(4)])
        averaged=vals.mean(0,dtype=np.float64)
        summary[typ]={"map_per_assignment":(100*vals[:,:,0].mean(1,dtype=np.float64)).tolist(),
            "map":float(100*averaged[:,0].mean()),"delta_vs_actual_95ci":study.ci(averaged[:,0],a["actual"][:,0],labels)}
    summary["class_minus_instance_95ci"]=study.ci(
        np.mean([a[f"class_{r}"][:,0] for r in range(4)],axis=0,dtype=np.float64),
        np.mean([a[f"instance_{r}"][:,0] for r in range(4)],axis=0,dtype=np.float64),labels)
    file=study.OUT/f"crossover-{split}.npz"
    np.savez_compressed(file,**a,**{"assignment_"+n:v for n,v in perms.items()},query_index=idx,class_id=labels)
    scores={n:(v.mean(0,dtype=np.float64)*100).tolist() for n,v in a.items()}
    encode.write_json(file.with_suffix(".json"),{"diagnostic_only":True,"hardware":torch.cuda.get_device_name(),
        "sources":{**study.sources(),"experiments/query_cue_dependence/crossover.py":encode.sha(Path(__file__))},
        "split":split,"queries":len(ql),"photos":len(gl),"coverage":cov,"classes":classes,"bank":meta["bank_sha256"],
        "eligible_for_swap":int((perms["instance_0"]!=np.arange(len(ql))).sum()),"source_photo_joined":paired_src,
        "distinct_source_photos":len(set(source)),"word_branch_ap_precision_permutation_error":margins,
        "seed":42,"replicates":4,"scores":scores,"conditional_swaps":summary,
        "npz_sha256":encode.sha(file),"seconds":time.monotonic()-start})
    print(split,scores["actual"],summary,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--split",choices=study.SPLITS[:2],required=True);run(p.parse_args().split)

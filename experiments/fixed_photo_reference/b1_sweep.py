"""User-authorized two-Sketchy tuning of the exact historical B1 query function."""

import argparse
import ast
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.fixed_photo_reference import bank,study
from experiments.text_visual_fusion import encode,evaluate,protocol
from tf_sbir import photo_analogy
from tf_sbir.text_visual_fusion import TextQuery,check_file


K_VALUES=(1,2,4,8,16,32,64,128,601)
BETAS=(10,30,100)
# At k=1 softmax always returns one. Two uniform-weight endpoints test the need for a temperature.
GRID=[(1,30)]+[(k,b) for k in K_VALUES[1:] for b in BETAS]+[(8,0),(601,0)]
ARMS=("text","patch","white","equal_words","dual_words")


def name(arm,k,beta):
    return f"{arm}/k{k}/beta{beta}"


def parse(n):
    arm,k,b=n.split("/")
    return arm,int(k[1:]),int(b[4:])


def sources():
    return {**study.sources(),**{p.relative_to(bank.ROOT).as_posix():encode.sha(p) for p in
        (Path(__file__),Path(photo_analogy.__file__),evaluate.HIST/"reference_query.py")}}


def archived_query():
    path=evaluate.HIST/"reference_query.py"
    check_file(path,protocol.REFERENCE_SHA)
    tree=ast.parse(path.read_bytes())
    definition=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="query")
    env={"torch":torch,"normalize":F.normalize}
    exec(compile(ast.Module(body=[definition],type_ignores=[]),str(path),"exec"),env)
    return env["query"]


def select():
    files=[bank.DEST/f"b1sweep-pilot-{s}.json" for s in bank.SPLITS[:2]]
    rs=[evaluate.read(f) for f in files]
    assert all(r["sources"]==sources() for r in rs)
    means={n:np.mean([r["scores"][n] for r in rs],axis=0).tolist() for n in rs[0]["scores"]}
    chosen={a:max([name(a,k,b) for k,b in GRID],key=lambda n:tuple(means[n])) for a in ARMS}
    # Evaluate the union of proposed configurations for each arm, plus the historical setting.
    # This gives exactly matched B1-only and image-only ablations and avoids mixing split winners.
    pairs=sorted({(8,30),*(parse(n)[1:] for n in chosen.values())})
    candidates=[name(a,k,b) for a in ARMS for k,b in pairs]
    encode.write_json(bank.DEST/"b1sweep-shortlist.json",{"sources":sources(),"pilot_winner_by_family":chosen,
        "candidates":candidates,"pairs":pairs,"scores":means,"inputs":[encode.sha(f) for f in files]})
    print(chosen,pairs,flush=True)


@torch.inference_mode()
def run(split,phase):
    start=time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if split=="tuberlin":
        lock=evaluate.read(bank.DEST/"decision.json")
        assert phase=="full" and lock["sweep_sources"]==sources()
        ids=lock["tu_sweep"]
    elif phase=="full":
        lock=evaluate.read(bank.DEST/"b1sweep-shortlist.json")
        assert lock["sources"]==sources()
        ids=lock["candidates"]
    else:
        ids=[name(a,k,b) for k,b in GRID for a in ARMS]
    pairs=sorted({parse(n)[1:] for n in ids})
    plan={pair:[a for a in ARMS if name(a,*pair) in ids] for pair in pairs}
    meta=evaluate.read(bank.DEST/"anchors.json")
    f=bank.DEST/"anchors.pt"
    assert meta["rows"]==meta["original"]==4096 and meta["rows_excluded"]==0 and encode.sha(f)==meta["bank_sha256"]
    ref=torch.load(f,mmap=True,weights_only=True)
    assert len(ref["ids"])==4096
    mu,white,_=photo_analogy.photo_metric(ref["patch"].cuda())
    _,rgb_white,dual=photo_analogy.photo_metric(ref["native"].cuda())
    q,g,ql,gl,rows,classes,cov=evaluate.load_split(bank.OLD,split)
    idx=study.subset(rows["sketch"]) if phase=="pilot" else np.arange(len(ql))
    q={k:v[idx] for k,v in q.items()}
    ql=ql[idx]
    tmodel=TextQuery(bank.ROOT/"baselines/text601_k8_sum/constants.pt")
    text=archived_query()
    wordfile=bank.ROOT/"baselines/text601_k8_sum/raw-text-bank.pt"
    check_file(wordfile,"c7ef4b484b47cac539b3127a4f19c7eda3ea48efd7892f4e7e761d43950a0b1e")
    bank_words=torch.load(wordfile,weights_only=True,map_location="cuda")
    qp=(100*(q["native"]@F.normalize(bank_words["source"].float(),dim=1).T)).softmax(1)
    gp=(100*(g["native"]@F.normalize(bank_words["target"].float(),dim=1).T)).softmax(1)
    qwhite=F.normalize((q["patch"]-mu)@white,dim=1)
    gwhite=F.normalize((g["patch"]-mu)@white,dim=1)
    rg=F.normalize(g["native"]@rgb_white,dim=1)
    mk,pk=(200,200) if split=="sketchy_2" else (0,100)
    hist=defaultdict(list)
    expected=evaluate.reference_check(tmodel,q["native"],text(tmodel,q["native"],8,30))
    for i in range(0,len(ql),64):
        sl=slice(i,i+64)
        p=q["patch"][sl]@g["patch"].T
        v=qwhite[sl]@gwhite.T
        w=qp[sl]@gp.T
        def score(label,sim,canonical=False):
            x=sim.cpu()
            if canonical:
                vals=evaluate.evaluate_batch(list(zip(x,ql[sl],strict=True)),gl,mk,pk)
            else:
                vals=evaluate.batched_metrics(x,ql[sl],gl,mk,pk)
                if i==0:
                    one=evaluate.evaluate_batch([(x[0],ql[0])],gl,mk,pk)
                    assert (vals[0]-one[0]).abs().max()<1e-6
            hist[label].append(vals)
        score("patch_only",p)
        score("white_only",v)
        for k,beta in pairs:
            t=text(tmodel,q["native"][sl],k,beta)
            b=t@g["native"].T
            bt=F.normalize(t@dual,dim=1)@rg.T
            sims={"text":b,"patch":.75*b+.25*p,"white":.75*b+.25*v,
                  "equal_words":w*(b+p)/2,"dual_words":w*(.75*bt+.25*v)}
            for arm in plan[k,beta]:
                label=name(arm,k,beta)
                exact=phase=="full" and ((arm,k,beta)==("text",8,30) or split=="tuberlin" and label==lock["primary"])
                score(label,sims[arm],exact)
        if i%512==0:print(phase,split,i,len(pairs),round(time.monotonic()-start,1),flush=True)
    arr={n:torch.cat(v).numpy() for n,v in hist.items()}
    if "text/k8/beta30" in arr:
        arr["baseline1"]=arr["text/k8/beta30"]
    file=bank.DEST/f"b1sweep-{phase}-{split}.npz"
    np.savez_compressed(file,**arr,query_index=idx,class_id=ql.numpy())
    means={k:(v.mean(0,dtype=np.float64)*100).tolist() for k,v in arr.items()}
    encode.write_json(file.with_suffix(".json"),{"sources":sources(),"phase":phase,"split":split,"pairs":pairs,
        "queries":len(ql),"photos":len(gl),"coverage":cov,"classes":classes,"scores":means,"seed":42,
        "bank":meta["bank_sha256"],"anchors":4096,"npz_sha256":encode.sha(file),"b1_replay_error":expected,
        "hardware":torch.cuda.get_device_name(),"seconds":time.monotonic()-start})
    for a in ARMS:
        print(split,a,max(((means[n],n) for n in ids if parse(n)[0]==a)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--shortlist",action="store_true")
    p.add_argument("--phase",choices=("pilot","full"),default="pilot")
    p.add_argument("--split",choices=bank.SPLITS)
    a=p.parse_args()
    if a.shortlist:select()
    else:run(a.split,a.phase)

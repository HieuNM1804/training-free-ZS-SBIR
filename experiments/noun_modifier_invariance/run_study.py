"""Run the locked single-sketch rule against complete original RGB galleries."""
import argparse
import hashlib
import json
import sys
import time

import torch
from torch.nn.functional import normalize

from make_bank import BASE, HERE, LEXICAL, ROOT, SPLITS, load_base, sha
from geometry import score_nouns
from diagnose import audit, exact_head_ids, summarize

sys.path.insert(0,str(LEXICAL))
from evaluate import reference, per_query_metrics, save_tensor, source_geometry


FULL = ("baseline","modifier","foreign","rotated")


def encode_text(base, ids, weights):
    text=(base.target[ids]*weights[:,:,None]).sum(1)
    result=normalize(((text@base.output_basis)*base.output_scale)@base.output_basis.T,dim=-1)
    return normalize(result,dim=-1).float()


def select_queries(base, bank, sketches, child, owners):
    result={}
    selected={}
    masses={}
    for batch in sketches.split(128):
        u=source_geometry(batch,base)
        scores=score_nouns(u,base.atoms,bank)
        # A superclass/subclass endpoint control, with identical single-word scoring for empty families.
        endpoints=scores["baseline"].clone()
        endpoints.scatter_reduce_(1,owners.expand(len(u),-1),u@child.T,reduce="amax",include_self=True)
        scores["parent_endpoint"]=(scores["baseline"]+endpoints)/2
        actions={}
        for n,score in scores.items():
            values,ids=score.topk(8)
            actions[n]=(ids,(30*values).softmax(1))
        actions["new_order_old_weights"]=(actions["modifier"][0],actions["baseline"][1])
        actions["old_order_new_weights"]=(actions["baseline"][0],actions["modifier"][1])
        for n,(ids,weight) in actions.items():
            result.setdefault(n,[]).append(encode_text(base,ids,weight))
            selected.setdefault(n,[]).append(ids.cpu())
            masses.setdefault(n,[]).append(weight.cpu())
    collate=lambda rows:{n:torch.cat(blocks) for n,blocks in rows.items()}
    result,selected,masses=map(collate,(result,selected,masses))
    original=reference.query(base,sketches,k=8,beta=30.)
    assert torch.equal(original,result["baseline"])
    return result,selected,masses


@torch.inference_mode()
def run(split,base,bank,words,child,owner):
    start=time.monotonic()
    sketch,gallery,y,gy,coverage=reference.load_split(split)
    out,ids,weights=select_queries(base,bank,sketch,child,owner)
    selections=HERE/(split+"-actions.pt")
    save_tensor(dict(ids=ids,weights={n:weights[n] for n in ("baseline","modifier")}),selections)
    print("FIXED",split,len(sketch),sha(selections),flush=True)
    old=json.loads((LEXICAL/(split+".json")).read_text())
    previous=LEXICAL/(split+"-evidence.pt")
    assert sha(previous)==old["evidence_sha256"] and coverage==old["coverage"] and reference.protocol()==old["protocol"]
    earlier=torch.load(previous,map_location="cpu",weights_only=True)
    assert y.equal(earlier["labels"])
    ap,precision={},{}
    metrics=per_query_metrics()
    for n in FULL:
        ap[n],precision[n],mk,pk=metrics(out[n],gallery,y,gy,split)
        print("FULL",split,n,float(ap[n].mean()),flush=True)
    assert earlier["aps"]["baseline"].equal(ap["baseline"]) and earlier["precisions"]["baseline"].equal(precision["baseline"])
    official=reference._retrieval_metrics(out["modifier"],gallery,y,gy,split)
    assert official[0]==ap["modifier"].mean() and official[1]==precision["modifier"].mean() and official[2:]==(mk,pk)
    probe=earlier["pilot_indices"]
    pilot={}
    for n in out:
        if n not in ap:
            a,b,_,_=metrics(out[n][probe],gallery,y[probe],gy,split)
        else:
            a,b=ap[n][probe],precision[n][probe]
        pilot[n]=(a,b)
    head=exact_head_ids(split,words)[y]
    eligible=(head>=0)&(bank["rank"].cpu()[head.clamp_min(0)]>0)
    reports={}
    for n in FULL:
        delta=ap[n].double()-ap["baseline"].double()
        hit=(ids[n]==head[:,None]).any(1)
        reports[n]=dict(mAP=float(ap[n].mean()),precision=float(precision[n].mean()),delta=float(delta.mean()),
                        delta_class_CI95=summarize(delta,y)["cluster_CI95"],
                        top8_order_changes=int((ids[n]!=ids["baseline"]).any(1).sum()),
                        top8_set_changes=int((ids[n].sort().values!=ids["baseline"].sort().values).any(1).sum()),
                        eligible_queries=int(eligible.sum()),eligible_classes=int(y[eligible].unique().numel()),
                        exact_head_top8_when_eligible=float(hit[eligible].double().mean()) if eligible.any() else None,
                        delta_when_eligible=float(delta[eligible].mean()) if eligible.any() else None)
    geometric,examples=audit(split,words,bank,source_geometry(sketch,base),source_geometry(gallery,base),y)
    file=HERE/(split+"-evidence.pt")
    save_tensor(dict(labels=y,head=head,eligible=eligible,ap=ap,precision=precision,pilot=pilot,probe=probe,diagnosis=examples),file)
    result=dict(split=split,queries=len(sketch),gallery=len(gallery),map_k=mk,p_k=pk,coverage=coverage,protocol=old["protocol"],
                primary="modifier",full_benchmark=True,inductive=True,unseen_splits_previously_inspected=True,
                inference="one sketch selects eight coarse text embeddings; final score is cosine to native unmodified RGB",
                original_evaluator_full_primary=True,full=reports,
                pilot_1024={n:dict(mAP=float(a.mean()),precision=float(b.mean())) for n,(a,b) in pilot.items()},
                delta_vs_foreign=summarize(ap["modifier"].double()-ap["foreign"].double(),y),
                delta_vs_rotated=summarize(ap["modifier"].double()-ap["rotated"].double(),y),
                label_informed_two_ranking_upper_gain=float((ap["modifier"].double()-ap["baseline"].double()).clamp_min(0).mean()),
                geometry_diagnostic=geometric,actions_sha256=sha(selections),evidence_sha256=sha(file),seconds=time.monotonic()-start)
    f=HERE/(split+".json")
    tmp=f.with_suffix(".partial")
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    tmp.replace(f)
    print("COMPLETE",split,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits",nargs="+",choices=SPLITS)
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    stats=json.loads((HERE/"bank.json").read_text())
    assert sha(HERE/"modifier-bank.pt")==stats["bank_sha256"] and sha(HERE/"families.json")==stats["families_sha256"]
    config=json.loads((BASE/"config.json").read_text())
    assert all(sha(BASE/n)==h for n,h in config["assets"].items())
    base=load_base("cuda")
    bank=torch.load(HERE/"modifier-bank.pt",map_location="cuda",weights_only=True)
    families=json.loads((HERE/"families.json").read_text())
    wordfile=ROOT/"text-retrieval-utility-v1/inputs/words20k.json"
    assert sha(wordfile)=="9f9e92d2baf7a3d3f239b81f3718994c8a4d7c24d0a4552cd940d8b30c573ae9" and sha(LEXICAL/"dictionary.pt")==stats["source_public_bank_sha256"]
    words=json.loads(wordfile.read_text())
    lex=torch.load(LEXICAL/"dictionary.pt",map_location="cpu",weights_only=True)["fine"]
    child=lex[[j-601 for group in families for j in group]].cuda()
    owner=torch.tensor([i for i,group in enumerate(families) for _ in group],device="cuda")
    for split in args.splits:
        assert not (HERE/(split+".json")).exists()
        run(split,base,bank,words,child,owner)

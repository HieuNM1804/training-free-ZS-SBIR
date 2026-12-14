"""Strict reference-free ablation. No photo outside the benchmark is read in this program."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.static_patch_read import study
from tf_sbir.text_visual_fusion import TextQuery

data = study.data
BRANCH = "research/reference-free-read"
PLAN = ("Remove every seen-dependent term, the reflection, and local soft evidence. "
        "Use unmodified historical B1, k 601 beta 30, and the original 601-word overlap. "
        "Cross B1 with a direct visual cosine using exactly the prior equal-weight average, "
        "with and without the unchanged overlap. Compare the same inputs under native and "
        "fixed patch reads. The sole reference-free transfer candidate is static_joint, only "
        "if both splits exceed 75 and it beats B1 times overlap and native_joint in each. "
        "No rescaling or parameter selection.")


def sources():
    return {**study.sources(),**study.common.sources(Path(__file__))}


@torch.inference_mode()
def run(split,commit):
    data.setup()
    q,g,ql,gl,paths,classes,coverage = data.evaluate.load_split(data.base.CACHE,split)
    n = len(ql)
    text = TextQuery(data.ROOT/"baselines/text601_k8_sum/constants.pt")
    b1 = data.base.historical()(text,q["native"],601,30)
    words = data.word_banks()
    a = (100*(q["native"] @ words["source"].T)).softmax(1)
    b = (100*(g["native"] @ words["target"].T)).softmax(1)
    src = study.pilot.origin.previous.original.match(paths,ql,gl)
    reader = study.common.capture.reader()
    visual,err = study.extract(reader,paths["sketch"]+paths["photo"])
    assert not any(p.requires_grad or p.grad is not None for p in reader.visual.parameters())
    arrays = dict(class_id=ql.numpy(),source_id=src.cpu().numpy(),query_index=np.arange(n))
    hist,results = defaultdict(list),{}
    for i in range(0,n,64):
        sl = slice(i,i+64)
        t,w = b1[sl] @ g["native"].T,a[sl] @ b.T
        tests = dict(b1=t,overlap=w,b1_overlap=t*w)
        for k in ("native","static"):
            v = visual[k][:n][sl] @ visual[k][n:].T
            tests[k+"_visual"] = v
            tests[k+"_pair"] = (t+v)/2
            tests[k+"_joint"] = w*tests[k+"_pair"]
        for name,score in tests.items():
            ap = data.metric(score,ql[sl],gl,split,canonical=i%4096==0)
            diag = study.pilot.origin.rows(score,src[sl],ql[sl].cuda(),gl.cuda()).cpu()
            hist[name].append(torch.cat((ap,diag),1))
        if i%1024==0:
            print("evaluated",i,flush=True)
    for k,blocks in hist.items():
        x = arrays[k] = torch.cat(blocks).numpy()
        results[k] = study.summarize(x)
        print(k,results[k],flush=True)
    f = data.OUT/f"clean-{split}.npz"
    np.savez_compressed(f,**arrays)
    data.encode.write_json(f.with_suffix(".json"),dict(seed=42,device=torch.cuda.get_device_name(),
        plan=PLAN,split=split,queries=n,photos=len(gl),coverage=coverage,classes=classes,anchors=0,
        k=601,beta=30,fold_error=err,sources=sources(),commit=commit,branch=BRANCH,results=results,
        columns=("AP","P",*study.pilot.origin.SINGLES),npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)

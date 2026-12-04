"""Read representative gains and losses with the two actual decoded noun lists."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.functional import normalize,cosine_similarity

HERE=Path(__file__).resolve().parent
ROOT=Path("/kaggle/working/clip-rank")
sys.path.insert(0,str(ROOT/"noun-modifier-invariance-v1"))
from make_bank import BASE,SPLITS,load_base,sha
from run_study import reference,source_geometry


def decode(u,base):
    val,ids=(u@base.atoms.T).topk(8)
    w=(30*val).softmax(1)
    v=(base.target[ids]*w[:,:,None]).sum(1)
    v=normalize(((v@base.output_basis)*base.output_scale)@base.output_basis.T)
    return v,ids,w


@torch.inference_mode()
def run(split,base,words,native):
    f=HERE/(split+"-evidence.pt")
    rep=json.loads((HERE/(split+".json")).read_text())
    assert sha(f)==rep["evidence_sha256"]
    saved=torch.load(f,map_location="cpu",weights_only=True)
    sketch,gallery,y,gy,_=reference.load_split(split)
    labels=json.loads((ROOT/"sketchy/classes.json").read_text())[split]
    gains=(saved["ap"]["reflected"]-saved["ap"]["baseline"]).numpy()
    result={}
    for name,rows in (("typical_gain",np.flatnonzero(gains>0)),("typical_loss",np.flatnonzero(gains<0))):
        if len(rows)==0:
            continue
        i=int(rows[np.argmin(np.abs(gains[rows]-np.median(gains[rows])))])
        u=source_geometry(sketch[i:i+1],base)
        q,ids,weights=decode(u,base)
        raw=cosine_similarity(q.float(),gallery).cpu().numpy()
        rel=(gy==y[i]).numpy()
        # Choose the strongest relevant RGB which falls behind a distractor or, if none, the top relevant RGB.
        wrong=np.flatnonzero(~rel)
        good=np.flatnonzero(rel)
        neg=int(wrong[np.argmax(raw[wrong])])
        missed=good[raw[good]<raw[neg]]
        pool=missed if len(missed) else good
        pos=int(pool[np.argmax(raw[pool])])
        a=normalize((normalize(base.atoms)[ids]*weights[:,:,None]).sum(1))
        images={}
        for kind,j in (("correct",pos),("distractor",neg)):
            g=gallery[j:j+1]
            candidates=normalize(g.double())@native.T
            candidates[:,ids[0]]=-torch.inf
            foil=int(candidates.argmax())
            h=normalize(base.atoms[foil:foil+1])
            axis=normalize(a-h)
            new=u-2*(u*axis).sum(1,keepdim=True)*axis
            newq,newids,_=decode(new,base)
            result_text=normalize(q-newq) if (q-newq).norm()>1e-9 else q
            images[kind]=dict(photo_index=j,photo_class=labels[int(gy[j])],foil=words[foil],shadow_contains_foil=foil in newids[0].tolist(),
                              counterfactual_nouns=[words[t] for t in newids[0]],baseline_cosine=float(raw[j]),
                              reflected_cosine=float(cosine_similarity(result_text.float(),g)))
        result[name]=dict(query=i,eligible_in_group=len(rows),category=labels[int(y[i])],AP_before=float(saved["ap"]["baseline"][i]),
                          AP_after=float(saved["ap"]["reflected"][i]),original_nouns=[words[t] for t in ids[0]],images=images)
    return result


if __name__=="__main__":
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=load_base("cuda")
    raw=normalize(torch.load(BASE/"raw-text-bank.pt",map_location="cuda",weights_only=True)["target"].double())
    word_file=ROOT/"text-retrieval-utility-v1/inputs/words20k.json"
    assert sha(word_file)=="9f9e92d2baf7a3d3f239b81f3718994c8a4d7c24d0a4552cd940d8b30c573ae9"
    words=json.loads(word_file.read_text())[:601]
    result={s:run(s,model,words,raw) for s in SPLITS}
    (HERE/"cases.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("CASES",{s:{k:v["category"] for k,v in x.items()} for s,x in result.items()},flush=True)

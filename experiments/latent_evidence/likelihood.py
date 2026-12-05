"""Tests whether averaging B1 noun evidence overconfidently scores ambiguous photos."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.latent_evidence import study
from experiments.text_visual_fusion import encode,evaluate
from tf_sbir.latent_evidence import Dictionaries,fixed_query


BASE=["baseline1","patch","previous"]
# The two temperatures are the unchanged beta of B1 and the native CLIP logit scale.
CANDIDATES=["previous","b1_expected_30","b1_expected_clip","b1_probability",
            "b1_linear_profile","pixel_probability","pixel_factor","pixel_to_text"]


def sources():
    return {**study.signature(),str(Path(__file__).relative_to(study.ROOT)):encode.sha(__file__)}


def shortlist():
    p=[evaluate.read(study.OUT/f"likelihood-pilot-{s}.json") for s in study.SPLITS[:2]]
    assert all(x["sources"]==sources() for x in p)
    scores={n:np.mean([x["scores"][n] for x in p],0).tolist() for n in CANDIDATES}
    ranked=sorted(CANDIDATES,key=lambda n:tuple(scores[n]),reverse=True)
    shortlist=list(dict.fromkeys(["previous",next(n for n in ranked if n.startswith("b1_")),
                                  next(n for n in ranked if n.startswith("pixel_")),ranked[0]]))
    encode.write_json(study.OUT/"likelihood-shortlist.json",{"sources":sources(),"scores":scores,
        "candidates":shortlist,"best":ranked[0],"input_sha256":[encode.sha(study.OUT/f"likelihood-pilot-{s}.json") for s in study.SPLITS[:2]]})
    print(ranked[0],scores[ranked[0]],shortlist,flush=True)


@torch.inference_mode()
def run(split,phase):
    torch.manual_seed(42);torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    start=time.monotonic()
    if split=="tuberlin":
        dec=evaluate.read(study.OUT/"decision.json");assert dec["likelihood_sources"]==sources()
        ids=dec["tu_likelihood"]
    elif phase=="full":
        selected=evaluate.read(study.OUT/"likelihood-shortlist.json");assert selected["sources"]==sources()
        ids=selected["candidates"]
    else: ids=CANDIDATES
    q,g,ql,gl,rows,classes,coverage=evaluate.load_split(study.CACHE,split)
    idx=study.select_queries(rows["sketch"]) if phase=="pilot" and split!="seen" else np.arange(len(ql))
    q={k:v[idx] for k,v in q.items()};ql=ql[idx]
    ck=next(Path("/kaggle/input").glob("*/*/clipvit32/ViT-B-32.pt"))
    m=Dictionaries(study.ROOT/"baselines/text601_k8_sum",ck)
    t,p=fixed_query(m.text,q["native"])
    atoms=m.text.output_atoms.float()
    length=atoms.norm(dim=1)
    nu=F.normalize(p*length,p=1,dim=1)
    direction=nu@F.normalize(atoms,dim=1)
    coherence=direction.norm(dim=1,keepdim=True)
    assert (t-F.normalize(direction,dim=1)).abs().max()<2e-6
    letters=g["native"]@F.normalize(atoms,dim=1).T
    norm={label:(torch.logsumexp(tau*letters,dim=1)-np.log(letters.shape[1]))/tau
          for label,tau in [("30",30.),("clip",m.scale)]}
    # Each normalized input guarantees a bounded photo-level correction and a finite Euclidean cosine realization.
    assert all(x.abs().max()<1 for x in norm.values())
    photo=(m.scale*(g["native"]@m.photo_words.T)).softmax(1)
    pixel=(m.scale*(q["native"]@m.sketch_words.T)).softmax(1)
    b1photo=(m.scale*letters).softmax(1)
    profile=F.normalize(letters-letters.mean(1,keepdim=True),dim=1)
    controls=["b1_expected_textonly","b1_probability_only","pixel_probability_only","pixel_no_visual","pixel_shuffle"]
    names=list(dict.fromkeys(BASE+ids+controls))
    hist={n:[] for n in names}
    max_error=0.
    for lo in range(0,len(idx),64):
        sl=slice(lo,lo+64)
        b=t[sl]@g["native"].T
        v=q["patch"][sl]@g["patch"].T
        f=.75*b+.25*v
        common=pixel[sl]@photo.T
        p_b=nu[sl]@b1photo.T
        assert common.min()>=0 and common.max()<=1.00001
        shuffled=pixel[sl].roll(301,dims=1)@photo.T
        # Expected log photo likelihood subtracts log Z(g) from the original B1 numerator.
        # Make it an actual cosine: orthogonal residual completes gallery vectors to the common norm sqrt(3).
        cq=coherence[sl]
        denominator=(3*(.75**2+.25**2+(.75/cq).square())).sqrt()
        expected={k:(f-.75*z[None,:]/cq)/denominator for k,z in norm.items()}
        normalized_words=F.normalize(nu[sl]-nu[sl].mean(1,keepdim=True),dim=1)@profile.T
        # Under independent categorical draws P(shared name)=sum p_q p_g. The positive directional
        # kernel (1+f)/2 is the dot product of [1, joint unit embedding]/sqrt(2).
        scores={"baseline1":b,"patch":v,"previous":f,
            "b1_expected_30":expected["30"],"b1_expected_clip":expected["clip"],
            "b1_expected_textonly":(b-norm["clip"][None,:]/cq)/(2*(1+cq.reciprocal().square())).sqrt(),
            "b1_probability":p_b*(1+f)/2,"b1_probability_only":p_b,
            "b1_linear_profile":.75*normalized_words+.25*v,
            "pixel_probability":common*(1+f)/2,"pixel_probability_only":common,"pixel_no_visual":common*(1+b)/2,
            "pixel_factor":common*f,"pixel_to_text":.75*(common*(1+b)/2)+.25*v,
            "pixel_shuffle":shuffled*(1+f)/2}
        for n in names:
            sims=scores[n].cpu()
            exact=phase=="full" and (n=="baseline1" or split=="tuberlin" and n==dec["primary"])
            values=study.metrics(sims,ql[sl],gl,split,exact)
            if lo==0:
                ref=study.metrics(sims[:1],ql[sl][:1],gl,split,True)
                max_error=max(max_error,(values[:1]-ref).abs().max().item())
                assert max_error<1e-6
            hist[n].append(values)
    hist={n:torch.cat(parts).numpy() for n,parts in hist.items()}
    file=study.OUT/f"likelihood-{phase}-{split}.npz"
    np.savez_compressed(file,**hist,query_index=idx,class_id=ql.numpy())
    scores={n:(v.mean(0,dtype=np.float64)*100).tolist() for n,v in hist.items()}
    encode.write_json(file.with_suffix(".json"),{"split":split,"phase":phase,"sources":sources(),
        "scores":scores,"npz_sha256":encode.sha(file),"queries":len(ql),"photos":len(gl),
        "coverage":coverage,"classes":classes,"seconds":time.monotonic()-start,"hardware":torch.cuda.get_device_name(),
        "canonical_error":max_error,"seed":42})
    print(split,sorted([(round(s[0],3),n) for n,s in scores.items()],reverse=True),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=("seen",)+study.SPLITS)
    p.add_argument("--phase",choices=("pilot","full"),default="pilot")
    p.add_argument("--shortlist",action="store_true")
    a=p.parse_args()
    if a.shortlist:shortlist()
    else:run(a.split,a.phase)

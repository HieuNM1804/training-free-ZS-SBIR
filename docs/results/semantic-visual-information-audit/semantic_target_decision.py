"""Full-KD decision capacity of two cross-fitted public profiles and a reproducible retrieval example."""

import json
from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image,ImageDraw,ImageFont,ImageOps
from torch.nn.functional import normalize

from gain_budget import all_paths,sha
from geometry import p,read
from semantic_measurement_budget import SEED,pair_contrast


def choose_scores(left,right,choose_left):
    return np.where(choose_left[:,None],left,right)


def best_scores(options):
    ap=options[:,:,0]
    winner=np.where(ap==ap.max(1,keepdims=True),options[:,:,1],-np.inf).argmax(1)
    return options[np.arange(len(winner)),winner]


def bit_capacity(a,b,base,readers,labels):
    w=np.abs(a[:,0]-b[:,0])
    low=np.minimum(a[:,0],b[:,0]).mean()
    top=best_scores(np.stack((a,b),axis=1))
    case={"oracle":(100*top.mean(0)).tolist(),"gain":pair_contrast(top,base,labels),
          "required_weighted_accuracy":{str(n):float((base[:,0].mean()+n/100-low)/w.mean()) for n in (4,5)},
          "non_tied_queries":int((w>0).sum()),"readers":{}}
    if not np.allclose(low+w.mean(),top[:,0].mean(),atol=1e-12,rtol=0):
        raise ValueError("Decision ceiling is inconsistent")
    for name,decide_a in readers.items():
        scored=choose_scores(a,b,decide_a)
        correct=np.where(decide_a,a[:,0]>=b[:,0],b[:,0]>=a[:,0])
        weighted=(w*correct).sum()/w.sum()
        if abs(low+weighted*w.mean()-scored[:,0].mean())>1e-12:
            raise ValueError("Weighted decision accuracy does not reconstruct full mean AP")
        case["readers"][name]={"metrics":(100*scored.mean(0)).tolist(),"weighted_accuracy":float(weighted)}
    return case


def show_case(path,images,labels):
    thumb_width=225
    thumb_height=190
    canvas=Image.new("RGB",(3*thumb_width,thumb_height+69),"white")
    draw=ImageDraw.Draw(canvas)
    try:
        font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",14)
    except OSError:
        font=ImageFont.load_default()
    for col,(file,lines) in enumerate(zip(images,labels,strict=True)):
        with Image.open(file) as io:
            tile=ImageOps.contain(io.convert("RGB"),(thumb_width-12,thumb_height-8),Image.Resampling.LANCZOS)
        left=col*thumb_width
        canvas.paste(tile,(left+(thumb_width-tile.width)//2,4+(thumb_height-8-tile.height)//2))
        for row,line in enumerate(lines):
            draw.text((left+8,thumb_height+row*18+6),line,fill="black",font=font)
    canvas.save(path,"JPEG",quality=92)


@torch.inference_mode()
def main(split):
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(1)
    archive=p/f"measurement-target-{split}.npz"
    with np.load(archive,allow_pickle=False) as trial:
        options=trial["scores_by_name"]
        base,truth=trial["semantic"],trial["labels"]
        old_photo,first,class_oracle=trial["known_photo_name"],trial["public_first"],trial["known_class_subjects"]
    with np.load(p/f"measurement-budget-{split}.npz",allow_pickle=False) as fixed:
        ids,words,peer_ids=fixed["query_ids"],fixed["word_ids"],fixed["photo_reference_ids"][:,1]
    meta=torch.load(p/f"gain-budget-{split}.pt",map_location="cpu",weights_only=True)
    qi,gi=meta["query_ids"].numpy(),meta["gallery_ids"].numpy()
    sources=meta["source_ids_in_gallery"].numpy()
    gl=meta["gallery_labels"].numpy()
    if not np.array_equal(ids,np.arange(len(qi))) or not np.array_equal(truth,meta["query_labels"].numpy()) or not np.array_equal(first,options[:,0]):
        raise ValueError("Parent row identities changed")
    _,photos,_=read("photo")
    _,qb,fb=read("sketch")
    images,qb,fb=photos[gi],qb[qi],fb[qi]
    rgb=normalize(images.double(),dim=1)
    sketch=(normalize(qb.double(),dim=1)+normalize(fb.double(),dim=1))/2
    draw,text=[torch.load(p/f"{n}.pt",weights_only=True).cuda() for n in ("drawing","photo")]
    model=torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt",map_location="cuda").eval()
    tau=float(model.logit_scale.exp())
    del model
    q=((tau*(qb@draw.T)).softmax(1)+(tau*(fb@draw.T)).softmax(1))/2
    photo_table=(tau*(images@text.T)).softmax(1)
    photo_word=photo_table.argmax(1).cpu().numpy()
    matr=photo_table.T.contiguous()
    cutoff=200 if split=="sketchy_2" else len(gl)
    rank1=np.concatenate([(part@matr).topk(cutoff,dim=1).indices[:,0].cpu().numpy() for part in q.split(192)])
    subject_ids=np.unique(sources)
    perclass=torch.stack([rgb[subject_ids[gl[subject_ids]==c]].sum(0) for c in range(int(gl.max())+1)])
    n=np.bincount(gl[subject_ids])
    if (n!=100).any():
        raise ValueError("Unexpected subject count for the class reference")
    mean=(perclass[truth]-rgb[sources])/99
    t0,t1=words[:,0],words[:,1]
    photo_direction=text[t0].double()-text[t1].double()
    draw_direction=draw[t0].double()-draw[t1].double()
    def prefers(vec,axis):
        return ((vec*axis).sum(1)>=0).cpu().numpy()
    yes={"always_first":np.ones(len(ids),dtype=bool),"drawing_margin":prefers(sketch,draw_direction),
         "photo_margin_on_sketch":prefers(sketch,photo_direction),"known_distinct_peer":prefers(rgb[peer_ids],photo_direction),
         "known_class_mean":prefers(mean,photo_direction),"known_source_photo":prefers(rgb[sources],photo_direction)}
    a,b=options[:,0],options[:,1]
    capacities={"first_or_second":bit_capacity(a,b,base,yes,truth),
                "raw_or_second":bit_capacity(base,b,base,yes,truth),
                "first_or_raw":bit_capacity(a,base,base,yes,truth)}
    upper={}
    for k in (1,2,4,8):
        forced=best_scores(options[:,:k])
        free=best_scores(np.concatenate((base[:,None],options[:,:k]),1))
        upper[str(k)]={"forced":(100*forced.mean(0)).tolist(),"or_baseline":(100*free.mean(0)).tolist()}
    classes=json.loads((p/"classes.json").read_bytes())
    overlap=set(classes["sketchy_1"])&set(classes["sketchy_2"])
    private=np.array([classes[split][c] not in overlap for c in truth])
    wrong=gl[rank1]!=truth
    new_word=photo_word[sources]!=t0
    change=old_photo[:,0]-first[:,0]
    allowed=private & wrong & new_word & (change>0.)
    eligible=np.flatnonzero(allowed)
    if not len(eligible):
        raise ValueError("Registered case stratum is empty")
    med=float(np.median(change[eligible]))
    example=int(eligible[np.argmin(np.abs(change[eligible]-med))])
    class_names=classes[split]
    vocab=json.loads((p/"words.json").read_bytes())
    qpaths=all_paths("sketch")
    ppaths=all_paths("photo")
    qpath=Path(qpaths[qi[example]])
    correct=Path(ppaths[gi[sources[example]]])
    wrong_photo=Path(ppaths[gi[rank1[example]]])
    snap=p/f"measurement-choice-{split}-example.jpg"
    show_case(snap,(qpath,correct,wrong_photo),(
        ("Sketch",class_names[truth[example]],"CLIP  "+vocab[t0[example]]),
        ("Source photo",class_names[truth[example]],"CLIP  "+vocab[photo_word[sources[example]]]),
        ("Baseline rank 1",class_names[gl[rank1[example]]],"CLIP  "+vocab[photo_word[rank1[example]]])))
    case={"id":example,"query":qpath.name,"source":correct.name,"wrong_rank1":wrong_photo.name,
          "true_class":class_names[truth[example]],"wrong_class":class_names[gl[rank1[example]]],
          "nominated_words":[vocab[i] for i in words[example]],"source_public_name":vocab[photo_word[sources[example]]],
          "wrong_rank1_public_name":vocab[photo_word[rank1[example]]],"eligible":len(eligible),
          "private_wrong":int((private&wrong).sum()),"private_queries":int(private.sum()),
          "median_gain_in_stratum":100*med,"example_gain":float(100*change[example]),
          "scores":{k:(100*v[example]).tolist() for k,v in (("semantic",base),("first_word",first),("known_photo_name",old_photo),("known_class",class_oracle))}}
    dest=p/f"measurement-choice-{split}.npz"
    np.savez_compressed(dest,query_ids=ids,first_wrong=wrong,eligible_example=allowed,baseline_winner=rank1,
                        labels=truth,first=a,second=b,semantic=base,**yes)
    out={"split":split,"seed":SEED,"queries":len(ids),"gallery":len(gi),"two_way":capacities,"selector_ceiling_by_count":upper,
         "case":case,"archive_sha256":sha(dest),"code_sha256":sha(Path(__file__)),"example_sha256":sha(snap),
         "target_archive_sha256":sha(archive),"kd_sha256":sha(p/"kd_eval.py")}
    (p/f"measurement-choice-{split}.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps({"case":case,"upper":upper}),flush=True)


if __name__=="__main__":
    if len(sys.argv)!=2 or sys.argv[1] not in ("sketchy_1","sketchy_2"):
        raise ValueError("An official Sketchy split is required")
    main(sys.argv[1])

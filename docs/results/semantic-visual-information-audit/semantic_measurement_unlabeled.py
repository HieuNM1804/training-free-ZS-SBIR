"""Can an unlabeled gallery or public text supply seven target margins for one independent query?"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from gain_budget import replay, sha
from geometry import p, read
from semantic_measurement_budget import SEED, ContrastSpace, as_unit, measured_query, pair_contrast


def decode(space, views, lengths, ref, drawing, scale):
    posterior, infeasible, _, _ = measured_query(space,views,lengths,(ref,ref),drawing,scale)
    return posterior, infeasible[:,0].cpu().numpy()


@torch.inference_mode()
def score(split, part):
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(1)
    meta = torch.load(p/f"gain-budget-{split}.pt", weights_only=True, map_location="cpu")
    parent = np.load(p/f"measurement-budget-{split}-part{part}.npz", allow_pickle=False)
    ids = parent["query_ids"]
    qi, gi = meta["query_ids"].tolist(), meta["gallery_ids"].tolist()
    _, source, flip = read("sketch")
    _, images, _ = read("photo")
    source, flip, images = source[qi], flip[qi], images[gi]
    reference = normalize(images.double(),dim=1)
    drawing, photo = [torch.load(p/f"{word}.pt",weights_only=True).cuda() for word in ("drawing","photo")]
    model = torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt",map_location="cuda").eval()
    scale = float(model.logit_scale.exp())
    del model
    photo_bank = (scale*(images @ photo.T)).softmax(1)
    drawing_probs = (scale*(source @ drawing.T)).softmax(1)
    flipped_probs = (scale*(flip @ drawing.T)).softmax(1)
    sketch_bank = (drawing_probs + flipped_probs)/2
    mat = photo_bank.T.contiguous()
    by_word = mat.argsort(dim=1,descending=True,stable=True)[:,:2]
    cutoff = 200 if split=="sketchy_2" else len(gi)
    level = torch.linspace(.75,-.75,cutoff)
    ordered = torch.stack((level,(1-level.square()).sqrt()),dim=1)
    unit = torch.tensor([[1.,0.]])
    pieces = {}
    for j in range(0,len(ids),192):
        ix = ids[j:j+192]
        x, f = source[ix], flip[ix]
        posterior = sketch_bank[ix]
        original_scores = posterior @ mat
        words = posterior.argsort(dim=1,descending=True,stable=True)[:,:8]
        if not np.array_equal(words.cpu().numpy(),parent["word_ids"][j:j+len(ix)]):
            raise ValueError("The independent sketch no longer nominates the same public words")
        space = ContrastSpace(words,drawing,photo)
        x_unit,x_length = as_unit(x)
        f_unit,f_length = as_unit(f)
        views, lengths = (x_unit,f_unit), (x_length,f_length)
        text_ref = normalize(photo[words[:,0]].double(),dim=1)
        text_probs, text_bad = decode(space,views,lengths,text_ref,drawing,scale)
        scores = {"word_text": text_probs @ mat}
        extras = {"bad_word_text":text_bad}
        nearest = original_scores.argsort(dim=1,descending=True,stable=True)[:,:2]
        for name, picks in (("query_photo",nearest),("word_photo",by_word[words[:,0]])):
            first,second = picks.unbind(dim=1)
            if (first==second).any():
                raise ValueError("Each gallery candidate needs a distinct reference")
            probs,bad = decode(space,views,lengths,reference[first],drawing,scale)
            replacement,bad_second = decode(space,views,lengths,reference[second],drawing,scale)
            raw_scores = probs @ mat
            # Only this candidate would otherwise contribute evidence to its own rank.
            second_scores = (replacement @ mat).gather(1,first[:,None])
            scores[name] = raw_scores.scatter(1,first[:,None],second_scores)
            extras["ids_"+name] = picks.cpu().numpy()
            extras["bad_"+name] = np.stack((bad,bad_second),axis=1)
        # Diagnostics and labels enter only after every score is fixed.
        for name, s in scores.items():
            order = s.topk(cutoff,dim=1).indices
            kd = replay(order,meta["query_labels"][ix],meta["gallery_labels"],split,unit,ordered)
            pieces.setdefault(name,[]).append(kd.numpy())
        for name,value in extras.items():
            pieces.setdefault(name,[]).append(value)
    out = {k:np.concatenate(v) for k,v in pieces.items()}
    dest = p/f"measurement-unlabeled-{split}-part{part}.npz"
    np.savez_compressed(dest,query_ids=ids,labels=parent["labels"],semantic=parent["semantic"],
                        code_sha256=np.array(sha(Path(__file__))),**out)
    print(json.dumps({"queries":len(ids),"sha256":sha(dest)}),flush=True)


def merge(split):
    shards=[np.load(p/f"measurement-unlabeled-{split}-part{i}.npz",allow_pickle=False) for i in (0,1)]
    expected_code = sha(Path(__file__))
    if any(part["code_sha256"].item()!=expected_code for part in shards):
        raise ValueError("The partial results were produced by a different revision")
    data={k:np.concatenate([part[k] for part in shards]) for k in shards[0].files if k!="code_sha256"}
    parent=json.loads((p/f"measurement-budget-{split}.json").read_bytes())
    if not np.array_equal(data["query_ids"],np.arange(parent["queries"])):
        raise ValueError("Missing official query IDs")
    meta=torch.load(p/f"gain-budget-{split}.pt",weights_only=True,map_location="cpu")
    classes=meta["gallery_labels"].numpy()
    truth=data["labels"]
    source=meta["source_ids_in_gallery"].numpy()
    with np.load(p/f"measurement-budget-{split}.npz",allow_pickle=False) as previous:
        if not np.array_equal(data["query_ids"],previous["query_ids"]):
            raise ValueError("Privileged and independent controls must use the same queries")
        peer_scores=previous["7_peer"]
    if not np.array_equal(data["semantic"],meta["original_KD"]["semantic"].numpy()):
        raise ValueError("The KD-SBIR baseline changed for at least one sketch")
    metrics, compar, refs = {},{},{}
    for method in ("semantic","word_text","word_photo","query_photo"):
        score=data[method]
        metrics[method]=(100*score.mean(axis=0)).tolist()
        if method!="semantic":
            compar[method]=pair_contrast(score,data["semantic"],truth)
        if "ids_"+method in data:
            first=data["ids_"+method][:,0]
            good=classes[first]==truth
            refs[method]={"correct_class_percent":float(100*good.mean()),
                          "exact_source_percent":float(100*(first==source).mean()),
                          "unique_photos_used":len(np.unique(first)),
                          "delta_when_right":(100*(score[good]-data["semantic"][good]).mean(0)).tolist(),
                          "delta_when_wrong":(100*(score[~good]-data["semantic"][~good]).mean(0)).tolist(),
                          "right_class_reference_minus_privileged_peer_same_queries":pair_contrast(score[good],peer_scores[good],truth[good])}
    archive=p/f"measurement-unlabeled-{split}.npz"
    np.savez_compressed(archive,**data)
    report={"split":split,"seed":SEED,"queries":len(truth),"gallery":parent["gallery"],"metric_rows":metrics,
            "comparisons":compar,"references":refs,"infeasible":{k[4:]:int(x.sum()) for k,x in data.items() if k.startswith("bad_")},
            "code_sha256":sha(Path(__file__)),"parent_code_sha256":sha(p/"semantic_measurement_budget.py"),
            "kd_sha256":sha(p/"kd_eval.py"),"archive_sha256":sha(archive)}
    (p/f"measurement-unlabeled-{split}.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(metrics),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    parser.add_argument("part",choices=("0","1","merge"))
    args=parser.parse_args()
    if args.part=="merge":
        merge(args.split)
    else:
        score(args.split,int(args.part))

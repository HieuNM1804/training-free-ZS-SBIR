"""Full-KD diagnostic for reading one or more target-domain semantic contrasts from one sketch."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from gain_budget import all_paths, replay, sha
from geometry import p, read


SEED = 42
SIZES = (2, 4, 8)
CONDITIONS = ("peer", "foil", "permuted", "same_sketch")


def reference_objects(own, labels, paths):
    """One distinct same-class subject per source, without looking at embeddings."""
    subjects = np.unique(own)
    by_class = []
    peer = np.full(len(labels), -1, np.int64)
    by_subject_hash = np.zeros(len(labels), np.uint64)
    for c in range(int(labels.max()) + 1):
        def digest(i):
            f = Path(paths[i])
            return hashlib.sha256(f"{SEED}/{f.parent.name}/{f.stem}".encode()).digest()

        group = sorted(subjects[labels[subjects] == c], key=digest)
        if len(group) < 2:
            raise ValueError("Each class needs at least two independent references")
        group = np.asarray(group, dtype=np.int64)
        by_class.append(group)
        peer[group] = np.roll(group, -1)
        for i in group:
            by_subject_hash[i] = int.from_bytes(digest(i)[8:16], "big")
    if np.any(peer[own] == own) or not np.array_equal(labels[peer[own]], labels[own]):
        raise ValueError("Same-class references must refer to different subjects")
    return peer, by_subject_hash, by_class


def foil_refs(foe, own, labels, seed_by_id, by_class):
    out = np.empty_like(foe)
    for i, (rival_id, query_source) in enumerate(zip(foe, own, strict=True)):
        group = by_class[labels[rival_id]]
        j = int(seed_by_id[query_source]) % len(group)
        if group[j] == rival_id:
            j = (j + 1) % len(group)
        out[i] = group[j]
    if np.any(out == foe) or np.any(labels[out] == labels[own]):
        raise ValueError("The foil control must use a distinct object in a wrong class")
    return out


class ContrastSpace:
    """Coordinates defined by the relative logit of the first word against each other word."""

    def __init__(self, chosen, sketch_text, photo_text):
        s = sketch_text[chosen].double()
        t = photo_text[chosen].double()
        self.design = (s[:, :1] - s[:, 1:]).transpose(1, 2)
        self.measurement = t[:, :1] - t[:, 1:]
        self.axes, self.triangular = torch.linalg.qr(self.design, mode="reduced")
        min_diagonal = self.triangular.diagonal(dim1=-2, dim2=-1).abs().min().item()
        if min_diagonal < 1e-7:
            raise ValueError("The selected words have linearly dependent contrasts")

    def coordinates(self, photo):
        measured = self.measurement @ photo.unsqueeze(-1)
        # design = Q R; R^T (Q^T z) has to equal the measured contrasts.
        coeff = torch.linalg.solve_triangular(self.triangular.mT, measured, upper=False)
        coeff_norm = coeff.norm(dim=1, keepdim=True)
        adjusted = coeff / coeff_norm.clamp_min(1.)
        return adjusted, measured, (coeff_norm.flatten() > 1. + 1e-10)

    def closest(self, unit_query, coeff):
        col = unit_query.unsqueeze(-1)
        complement = col - self.axes @ (self.axes.mT @ col)
        denom = complement.norm(dim=1, keepdim=True)
        if denom.min().item() < 1e-9:
            raise ValueError("The nearest direction is not unique")
        radius = (1 - coeff.square().sum(dim=1, keepdim=True)).clamp_min(0.).sqrt()
        corrected = (self.axes @ coeff + radius * complement / denom).squeeze(-1)
        if (corrected.norm(dim=1) - 1).abs().max().item() > 1e-8:
            raise ValueError("Nearest compatible point is off the sphere")
        return corrected


def as_unit(z):
    length = z.double().norm(dim=1, keepdim=True)
    return z.double() / length, length


def measured_query(space, originals, lengths, refs, text, tau):
    views = []
    infeasible = []
    max_error = 0.
    max_unconstrained_error = 0.
    for q, length, reference in zip(originals, lengths, refs, strict=True):
        coord, target, bad = space.coordinates(reference)
        corrected = space.closest(q, coord)
        residual = (space.design.mT @ corrected.unsqueeze(-1) - target).abs().amax((1,2))
        if (~bad).any():
            max_error = max(max_error, residual[~bad].max().item())
        max_unconstrained_error = max(max_unconstrained_error, residual.max().item())
        infeasible.append(bad)
        views.append((tau * ((length * corrected).float() @ text.T)).softmax(1))
    if max_error > 1e-8:
        raise ValueError(f"A feasible observation changed during transfer ({max_error})")
    return (views[0]+views[1])/2, torch.stack(infeasible,dim=1), max_error, max_unconstrained_error


def sign_only(originals, lengths, axis, positive, sketch_text, tau):
    views = []
    sign = 1. if positive else -1.
    for x, length in zip(originals, lengths, strict=True):
        margin = (x * axis).sum(dim=1, keepdim=True)
        dest = x + (sign * margin.abs() - margin) * axis
        if (dest.norm(dim=1)-1).abs().max().item() > 1e-8:
            raise ValueError("Reflection changed the sphere")
        views.append((tau*((length*dest).float() @ sketch_text.T)).softmax(1))
    return (views[0]+views[1])/2


def separate_pair_changes(before, after, words):
    a, b = before.gather(1,words).double(), after.gather(1,words).double()
    mass_a, mass_b = a.sum(1,keepdim=True), b.sum(1,keepdim=True)
    inside = before.clone().scatter(1,words,(mass_a*b/mass_b).float())
    outside = after.clone().scatter(1,words,(mass_b*a/mass_a).float())
    if max((inside.sum(1)-1).abs().max(),(outside.sum(1)-1).abs().max()).item() > 2e-6:
        raise ValueError("Mass was not conserved")
    return inside, outside


@torch.inference_mode()
def run_part(split, part):
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(1)
    classes = json.loads((p/"classes.json").read_bytes())[split]
    archive = torch.load(p/f"gain-budget-{split}.pt",weights_only=True,map_location="cpu")
    qi, gi = archive["query_ids"].tolist(), archive["gallery_ids"].tolist()
    query_labels, gallery_labels = archive["query_labels"], archive["gallery_labels"]
    own = archive["source_ids_in_gallery"].numpy()
    labels = gallery_labels.numpy()
    gn, all_photos, _ = read("photo")
    sn, all_sketches, all_flips = read("sketch")
    if [gn[i] for i in gi] != [classes[c] for c in labels] or [sn[i] for i in qi] != [classes[c] for c in query_labels]:
        raise ValueError("The semantic cache differs from the official reference order")
    sketches, flips, photos = all_sketches[qi], all_flips[qi], all_photos[gi]
    picture_paths = all_paths("photo")
    peer, seed_by_id, by_class = reference_objects(own,labels,[picture_paths[i] for i in gi])
    t_s, t_p = [torch.load(p/f"{token}.pt",weights_only=True).cuda() for token in ("drawing","photo")]
    clip = torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt",map_location="cuda").eval()
    tau = float(clip.logit_scale.exp())
    del clip
    q0 = (tau*(sketches @ t_s.T)).softmax(1)
    q1 = (tau*(flips @ t_s.T)).softmax(1)
    baseline = (q0+q1)/2
    photo_index = (tau*(photos @ t_p.T)).softmax(1)
    matrix = photo_index.T.contiguous()

    cutoff = 200 if split == "sketchy_2" else len(gi)
    level = torch.linspace(.75,-.75,cutoff)
    feature = torch.stack((level,(1-level.square()).sqrt()),dim=1)
    unit = torch.tensor([[1.,0.]])
    cut = (len(qi)//2//192)*192
    indices = np.arange(cut) if part==0 else np.arange(cut,len(qi))
    shuffled = torch.as_tensor(np.random.default_rng(SEED).permutation(len(t_s)),device="cuda")
    photos_u = F.normalize(photos.double(),dim=1)
    gl = gallery_labels.cuda()
    ql = query_labels.cuda()

    measured, bad_rows = {}, {}
    num_err, worst_err = 0., 0.
    foe_list, references, names_list, peer_bits, foil_bits = [], [], [], [], []
    for j in range(0,len(indices),192):
        ids = indices[j:j+192]
        query = baseline[ids]
        nominated = query.argsort(dim=1,descending=True,stable=True)[:,:max(SIZES)]
        names_list.append(nominated.cpu().numpy())
        s = query @ matrix

        def evaluate_scores(name,scores):
            order = scores.topk(cutoff,dim=1).indices
            result = replay(order,query_labels[ids],gallery_labels,split,unit,feature)
            measured.setdefault(name,[]).append(result.numpy())

        def evaluate(name,proposal):
            evaluate_scores(name,proposal @ matrix)

        evaluate_scores("semantic",s)
        opponent = s.masked_fill(ql[ids,None] == gl[None,:],-torch.inf).argmax(1).cpu().numpy()
        foe = foil_refs(opponent,own[ids],labels,seed_by_id,by_class)
        pp = peer[own[ids]]
        foe_list.append(opponent)
        references.append(np.column_stack((own[ids],pp,foe)))
        from_peer = photos_u[pp]
        from_foil = photos_u[foe]
        xx,xxnorm = as_unit(sketches[ids])
        ff,ffnorm = as_unit(flips[ids])
        original = (xx,ff)
        lengths = (xxnorm,ffnorm)
        evaluate("all_peer",photo_index[pp])
        for size in SIZES:
            name = nominated[:,:size]
            space = ContrastSpace(name,t_s,t_p)
            permuted = ContrastSpace(shuffled[name],t_s,t_p)
            if size==2:
                a,b = name.T
                direction = F.normalize((t_s[a]-t_s[b]).double(),dim=1)
                for yes in (False,True):
                    proposal = sign_only(original,lengths,direction,yes,t_s,tau)
                    evaluate("bit_a" if yes else "bit_b",proposal)
                diff = (t_p[a]-t_p[b]).double()
                peer_bits.append(((from_peer*diff).sum(1)>=0).cpu().numpy())
                foil_bits.append(((from_foil*diff).sum(1)>=0).cpu().numpy())

            conditions=[("peer",space,(from_peer,from_peer)),("foil",space,(from_foil,from_foil)),
                        ("permuted",permuted,(from_peer,from_peer)),("same_sketch",space,original)]
            if size==8:
                origin=photos_u[own[ids]]
                conditions.append(("own_source",space,(origin,origin)))
            for key,target_space,source in conditions:
                tag=f"{size-1}_"+key
                proposal,bad,err,case_err=measured_query(target_space,original,lengths,source,t_s,tau)
                evaluate(tag,proposal)
                bad_rows.setdefault(tag,[]).append(bad.cpu().numpy())
                num_err, worst_err = max(num_err,err), max(worst_err,case_err)
                if size==2 and key=="peer":
                    inside,outside=separate_pair_changes(query,proposal,name)
                    evaluate("1_pair_only",inside)
                    evaluate("1_outside_and_mass",outside)
    merged = {k:np.concatenate(v) for k,v in measured.items()}
    ref = archive["original_KD"]["semantic"][indices].numpy()
    if not np.array_equal(merged["semantic"],ref):
        raise ValueError(f"Baseline differs from original per-query KD by {np.max(np.abs(merged['semantic']-ref))}")
    bits,foil=np.concatenate(peer_bits),np.concatenate(foil_bits)
    merged["bit_peer"]=np.where(bits[:,None],merged["bit_a"],merged["bit_b"])
    merged["bit_foil"]=np.where(foil[:,None],merged["bit_a"],merged["bit_b"])
    oracle=np.stack((merged["bit_a"],merged["bit_b"],merged["semantic"]),1)
    ap=oracle[:,:,0]
    pick=np.where(ap==ap.max(1,keepdims=True),oracle[:,:,1],-np.inf).argmax(1)
    merged["best_bit_or_keep"]=oracle[np.arange(len(indices)),pick]
    out=p/f"measurement-budget-{split}-part{part}.npz"
    np.savez_compressed(out,query_ids=indices,labels=query_labels[indices].numpy(),query_cache_ids=np.array(qi)[indices],
                        photo_reference_ids=np.concatenate(references),foil_winning_id=np.concatenate(foe_list),
                        word_ids=np.concatenate(names_list),peer_bit=bits,foil_bit=foil,word_permutation=shuffled.cpu().numpy(),
                        numeric_error=np.array([num_err,worst_err]),
                        **{"bad_"+k:np.concatenate(v) for k,v in bad_rows.items()},**merged)
    print(json.dumps({"n":len(indices),"conditions":len(merged),"score_sha":sha(out),"device":torch.cuda.get_device_name()}),flush=True)


def pair_contrast(x,y,labels):
    dif=(x-y)*100
    cls=np.unique(labels)
    size=np.array([(labels==k).sum() for k in cls])
    sums=np.array([dif[labels==k].sum(0) for k in cls])
    choose=np.random.default_rng(SEED).integers(len(cls),size=(10000,len(cls)))
    means=sums[choose].sum(1)/size[choose].sum(1)[:,None]
    return {"points":dif.mean(0).tolist(),"ci95":np.quantile(means,[.025,.975],axis=0).tolist()}


def value_of_measurement(good,bad,raw):
    high,low,base=(100*x[:,0] for x in (good,bad,raw))
    net=high.mean()-low.mean()
    top=np.sort(np.maximum(high-base,0))[::-1]
    cum=np.cumsum(top)/len(top)
    summary={}
    for target in (4,5):
        loc=np.flatnonzero(cum>=target)
        summary[str(target)]={"required_reliability_if_independent_of_query":None if net<=0 else float((base.mean()+target-low.mean())/net),
                              "minimum_oracle_fraction_with_raw_fallback":float((1+loc[0])/len(top)) if len(loc) else None}
    return summary


def merge(split):
    classes=json.loads((p/"classes.json").read_bytes())
    ref=json.loads((p/f"gain-budget-{split}.json").read_bytes())
    shards=[np.load(p/f"measurement-budget-{split}-part{j}.npz",allow_pickle=False) for j in (0,1)]
    if not np.array_equal(shards[0]["word_permutation"],shards[1]["word_permutation"]):
        raise ValueError("The control permutation changed between shards")
    data={k:np.concatenate([part[k] for part in shards]) for k in shards[0].files if k not in ("numeric_error","word_permutation")}
    if not np.array_equal(data["query_ids"],np.arange(ref["queries"])):
        raise ValueError("Not all unseen queries were scored")
    errors=np.maximum(shards[0]["numeric_error"],shards[1]["numeric_error"])
    labels=data["labels"]
    shared=set(classes["sketchy_1"]) & set(classes["sketchy_2"])
    private=np.array([classes[split][i] not in shared for i in labels])
    ids=["semantic","bit_a","bit_b","bit_peer","bit_foil","best_bit_or_keep","all_peer","1_pair_only","1_outside_and_mass","7_own_source"]
    ids.extend(f"{k-1}_{condition}" for k in SIZES for condition in CONDITIONS)
    metrics={name:(100*data[name].mean(0)).tolist() for name in ids}
    if not np.allclose(metrics["semantic"],ref["global_KD_percents"]["semantic"],atol=1e-9,rtol=0):
        raise ValueError("Mismatch with official full split")
    comparisons, private_deltas, budgets={},{},{}
    for k in ("bit","1","3","7"):
        lead=data[k+"_peer"]
        for control in (["semantic","bit_foil"] if k=="bit" else ["semantic",k+"_same_sketch",k+"_permuted",k+"_foil"]):
            comp=k+"_peer_minus_"+control
            comparisons[comp]=pair_contrast(lead,data[control],labels)
            private_deltas[comp]=(100*(lead[private]-data[control][private]).mean(0)).tolist()
        budgets[k]=value_of_measurement(lead,data[k+"_foil"],data["semantic"])
    within=data["1_pair_only"]
    rest=data["1_outside_and_mass"]
    s=data["semantic"];g=data["1_peer"]
    inside=50*((within-s)+(g-rest)).mean(0)
    outside=50*((rest-s)+(g-within)).mean(0)
    if not np.allclose(inside+outside,100*(g-s).mean(0),rtol=0,atol=1e-9):raise ValueError("Attribution identity failed")
    archive=p/f"measurement-budget-{split}.npz"
    np.savez_compressed(archive,**data,word_permutation=shards[0]["word_permutation"],numeric_error=errors)
    out={"split":split,"seed":SEED,"queries":len(labels),"gallery":ref["gallery"],"metric_rows":metrics,
         "source_objects":int(len(np.unique(data["photo_reference_ids"][:,0]))),"comparisons":comparisons,
         "private_classes":int(len(np.unique(labels[private]))),"private_queries":int(private.sum()),"private_deltas":private_deltas,
         "observation_budgets":budgets,"one_real_component_contributions":{"pair_odds":inside.tolist(),"other_coordinates_and_pair_mass":outside.tolist()},
         "infeasible_observations":{k[4:]:int(v.sum()) for k,v in data.items() if k.startswith("bad_")},
         "max_feasible_residual":float(errors[0]),"max_residual_including_infeasible":float(errors[1]),
         "code_sha256":sha(Path(__file__)),"kd_sha256":sha(p/"kd_eval.py"),"archive_sha256":sha(archive)}
    (p/f"measurement-budget-{split}.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps({"raw":metrics["semantic"],"bit":metrics["bit_peer"],"one":metrics["1_peer"],
                      "three":metrics["3_peer"],"seven":metrics["7_peer"]}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    parser.add_argument("part",choices=("0","1","merge"))
    args=parser.parse_args()
    if args.part=="merge":
        merge(args.split)
    else:
        run_part(args.split,int(args.part))

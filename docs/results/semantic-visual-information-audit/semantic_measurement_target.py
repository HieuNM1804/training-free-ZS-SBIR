"""Can the seven contrasts of a random same-class photo be replaced by a reproducible target?"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from gain_budget import replay, sha
from geometry import p, read
from semantic_measurement_budget import SEED, ContrastSpace, as_unit, measured_query, pair_contrast


WORDS = 8
MODES = ("semantic", "native", "public_first", "permuted_first", "public_full",
         "public_complement", "public_measured", "known_photo_name", "known_class_all",
         "known_class_subjects", "half_subject_target")
SELECTORS = ("public_full", "public_complement", "public_measured")
OBSERVATIONS = ("peer_variance", "squared_bias_to_mean", "native_risk_for_random_peer",
                "two_class_halves_mse", "rival_half_mse", "two_class_halves_sign_agreement",
                "rival_half_sign_agreement", "two_distinct_peers_sign_agreement",
                "two_class_choice_native_photo", "two_class_choice_drawing")


def gallery_halves(ids):
    def fold(i):
        return hashlib.sha256(f"{SEED}/gallery-image/{int(i)}".encode()).digest()[0] & 1
    return np.array([fold(i) for i in ids], dtype=np.int64)


class GroupTable:
    """Build means on CPU in canonical order so small GPU reductions cannot change group selection."""

    def __init__(self, all_vectors, keys, members, group_count):
        index = torch.as_tensor(np.flatnonzero(members))
        selected_keys = keys[index]
        totals = torch.zeros((group_count, all_vectors.shape[1]), dtype=torch.float64)
        totals.index_add_(0, selected_keys, all_vectors[index])
        counts = torch.bincount(selected_keys, minlength=group_count)
        self.means = (totals / counts.clamp_min(1)[:, None]).cuda()
        self.counts = counts.cuda()

    def excluding_source(self, groups, source_vectors, subtract):
        counts = self.counts[groups]
        kept = counts - subtract.long()
        sums = self.means[groups]*counts[:,None] - subtract[:,None]*source_vectors
        return sums / kept.clamp_min(1)[:,None], kept


def held_mean(values, mask):
    counts = mask.sum(dim=1)
    if counts.min().item() < 1:
        raise ValueError("An independent half lacks a reference")
    return (values*mask[:,:,None]).sum(dim=1)/counts[:,None]


def distance(a,b):
    return (a-b).square().mean(dim=-1)


def choose_left(x, left, right):
    dl,dr = distance(x,left),distance(x,right)
    return (dl < dr).double() + .5*(dl == dr).double()


def measure_repeatability(space, views, truth, rival, own, rival_id, subjects, gallery_folds, image_bank):
    target_ids, rival_ids = subjects[truth],subjects[rival]
    if (truth==rival).any():
        raise ValueError("A reference class equals its foil")
    target_margins = image_bank[target_ids] @ space.measurement.mT
    rival_margins = image_bank[rival_ids] @ space.measurement.mT
    eligible = target_ids!=own[:,None]
    foil_ok = rival_ids!=rival_id[:,None]
    counts = eligible.sum(1)
    if not (counts==99).all():
        raise ValueError("Expected exactly 99 other physical source subjects")
    mu = held_mean(target_margins,eligible)
    query = (views[0]+views[1])/2
    native = (space.measurement @ query.unsqueeze(-1)).squeeze(-1)
    drawing = (space.design.mT @ query.unsqueeze(-1)).squeeze(-1)
    variance = (distance(target_margins,mu[:,None])*eligible).sum(1)/counts
    bias = distance(native,mu)
    risk = (distance(target_margins,native[:,None])*eligible).sum(1)/counts
    if (risk-variance-bias).abs().max().item() > 1e-12:
        raise ValueError("The conditional variance identity failed")
    pos = ((target_margins>=0)&eligible[:,:,None]).sum(1).double()
    neg = counts[:,None]-pos
    pair_sign = ((pos*(pos-1)+neg*(neg-1))/(counts*(counts-1))[:,None]).mean(1)
    true_halves = [held_mean(target_margins,eligible & (gallery_folds[target_ids]==f)) for f in (0,1)]
    foil_halves = [held_mean(rival_margins,foil_ok & (gallery_folds[rival_ids]==f)) for f in (0,1)]
    t0,t1 = true_halves
    f0,f1 = foil_halves
    def agree(a,b):
        return ((a>=0)==(b>=0)).double().mean(1)
    def choice(v):
        return (choose_left(v,t0,f0)+choose_left(v,t1,f1))/2
    return torch.stack((variance,bias,risk,distance(t0,t1),(distance(t0,f1)+distance(t1,f0))/2,
                        agree(t0,t1),(agree(t0,f1)+agree(t1,f0))/2,pair_sign,
                        choice(native),choice(drawing)),dim=1)


def decode(space, views, lengths, refs, drawing, scale):
    posterior,infeasible,_,_ = measured_query(space,views,lengths,refs,drawing,scale)
    return posterior, int(infeasible.sum())


def nearest_groups(query, means, counts, axes):
    diff = query[:,None,:]-means
    full = diff.square().sum(dim=2)
    in_plane = (diff@axes).square().sum(dim=2)
    outside = (full-in_plane).clamp_min(0.)
    return [score.masked_fill(counts==0,torch.inf).argmin(1) for score in (full,outside,in_plane)]


def group_statistics(photos, target_keys, labels, owned, fold):
    vectors = photos.cpu()
    name_ids = target_keys.cpu()
    count = int(labels.max())+1
    subject_mask = np.zeros(len(fold),dtype=bool)
    subject_mask[np.unique(owned)] = True
    result = []
    for held in (0,1):
        use = fold!=held
        members = np.flatnonzero(use)
        rng = np.random.default_rng(np.random.SeedSequence([SEED,held]))
        shuffled = name_ids.clone()
        shuffled[members] = name_ids[rng.permutation(members)]
        tables={"public":GroupTable(vectors,name_ids,use,601),
                "permuted":GroupTable(vectors,shuffled,use,601),
                "class":GroupTable(vectors,labels,use,count),
                "subject_class":GroupTable(vectors,labels,use & subject_mask,count)}
        if not torch.equal(tables["public"].counts,tables["permuted"].counts):
            raise ValueError("The shuffled control must preserve every word-group count")
        result.append(tables)
    return result


def reading(proposal, matrix, exists, fallback):
    return torch.where(exists[:,None],proposal@matrix,fallback)


@torch.inference_mode()
def run_part(split, part):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    meta = torch.load(p/f"gain-budget-{split}.pt",map_location="cpu",weights_only=True)
    with np.load(p/f"measurement-budget-{split}.npz",allow_pickle=False) as old:
        fixed_words,wrong_ids = old["word_ids"],old["foil_winning_id"]
        native_previous,raw_previous = old["7_same_sketch"],old["semantic"]
    qi,gi = meta["query_ids"].numpy(),meta["gallery_ids"].numpy()
    own = meta["source_ids_in_gallery"].numpy()
    y, labels = meta["query_labels"],meta["gallery_labels"]
    _,all_photos,_ = read("photo")
    _,all_sketches,all_flips = read("sketch")
    photos,sketches,flips = all_photos[gi], all_sketches[qi], all_flips[qi]
    image_bank = normalize(photos.double(),dim=1)
    drawing,photo = [torch.load(p/f"{name}.pt",weights_only=True).cuda() for name in ("drawing","photo")]
    model = torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt",map_location="cuda").eval()
    scale = float(model.logit_scale.exp())
    del model
    baseline = ((scale*(sketches@drawing.T)).softmax(1)+(scale*(flips@drawing.T)).softmax(1))/2
    gallery = (scale*(photos@photo.T)).softmax(1)
    keys = gallery.argmax(dim=1)
    full_matrix = gallery.T.contiguous()
    fold = gallery_halves(gi)
    tables = group_statistics(image_bank,keys,labels,own,fold)
    fold_cuda = torch.as_tensor(fold,device="cuda")
    columns = [torch.as_tensor(np.flatnonzero(fold==h),device="cuda") for h in (0,1)]
    gallery_by_half = [gallery[ids].T.contiguous() for ids in columns]
    source_ids = np.unique(own)
    subject_index = np.stack([source_ids[labels.numpy()[source_ids]==c] for c in range(int(labels.max())+1)])
    subjects = torch.as_tensor(subject_index,device="cuda")
    gl = labels.cuda()
    cut = (len(qi)//2//192)*192
    indices = np.arange(cut) if part==0 else np.arange(cut,len(qi))
    k = 200 if split=="sketchy_2" else len(gi)
    level = torch.linspace(.75,-.75,k)
    features = torch.stack((level,(1-level.square()).sqrt()),dim=1)
    unit = torch.tensor([[1.,0.]])
    metrics = {key:[] for key in MODES}
    fixed_rows, measured_stats, available, choices, source_word_match = [],[],[],[],[]
    bad_total = 0
    for start in range(0,len(indices),192):
        ids = indices[start:start+192]
        q = baseline[ids]
        words = q.argsort(dim=1,descending=True,stable=True)[:,:WORDS]
        if not np.array_equal(words.cpu().numpy(),fixed_words[ids]):
            raise ValueError("Word order changed")
        x,nx = as_unit(sketches[ids])
        f,nf = as_unit(flips[ids])
        views,lengths = (x,f),(nx,nf)
        space = ContrastSpace(words,drawing,photo)
        photo_axes = torch.linalg.qr(space.measurement.mT,mode="reduced")[0]
        qmean = (x+f)/2
        truth = y[ids].cuda()
        current_source = torch.as_tensor(own[ids],device="cuda")
        current_photos = image_bank[current_source]
        foil = torch.as_tensor(wrong_ids[ids],device="cuda")
        measured_stats.append(measure_repeatability(space,views,truth,gl[foil],current_source,foil,subjects,fold_cuda,image_bank).cpu().numpy())
        source_word_match.append((keys[current_source]==words[:,0]).cpu().numpy())
        raw = q@full_matrix
        native,bad = decode(space,views,lengths,views,drawing,scale)
        bad_total += bad
        batch_scores = {name:torch.empty_like(raw) for name in MODES[2:]}
        batch_scores.update(semantic=raw,native=native@full_matrix)
        fixed_scores = torch.empty((WORDS,len(ids),len(gi)),device="cuda")
        fold_counts, fold_choices = [],[]
        for h in (0,1):
            table = tables[h]
            col,mat = columns[h],gallery_by_half[h]
            default = raw[:,col]
            public = table["public"]
            means,counts = public.means[words],public.counts[words]
            nearest = nearest_groups(qmean,means,counts,photo_axes)
            fold_counts.append(counts.cpu().numpy())
            fold_choices.append(torch.stack(nearest,dim=1).cpu().numpy())
            by_name = []
            for j in range(WORDS):
                ref = means[:,j]
                prob,bad = decode(space,views,lengths,(ref,ref),drawing,scale)
                bad_total += bad
                scores = reading(prob,mat,counts[:,j]>0,default)
                fixed_scores[j][:,col] = scores
                by_name.append(scores)
            choices_here = torch.stack(by_name,dim=1)
            batch_scores["public_first"][:,col] = by_name[0]
            for key,pick in zip(SELECTORS,nearest,strict=True):
                batch_scores[key][:,col] = choices_here[torch.arange(len(ids),device="cuda"),pick]
            first = words[:,0]
            perm = table["permuted"]
            refs = {"permuted_first":(perm.means[first],perm.counts[first])}
            subtract = fold_cuda[current_source]!=h
            refs["known_photo_name"] = public.excluding_source(keys[current_source],current_photos,subtract)
            refs["known_class_all"] = table["class"].excluding_source(truth,current_photos,subtract)
            refs["known_class_subjects"] = table["subject_class"].excluding_source(truth,current_photos,subtract)
            for key,(center,size) in refs.items():
                prob,bad = decode(space,views,lengths,(center,center),drawing,scale)
                bad_total += bad
                batch_scores[key][:,col] = reading(prob,mat,size>0,default)
                if key=="known_class_subjects":
                    half,bad = decode(space,views,lengths,((x+center)/2,(f+center)/2),drawing,scale)
                    bad_total += bad
                    batch_scores["half_subject_target"][:,col] = reading(half,mat,size>0,default)
        def evaluate(scores):
            order = scores.topk(k,dim=1).indices
            return replay(order,y[ids],labels,split,unit,features).numpy()
        for name in MODES:
            metrics[name].append(evaluate(batch_scores[name]))
        fixed_rows.append(np.stack([metrics["public_first"][-1]]+[evaluate(fixed_scores[j]) for j in range(1,WORDS)],axis=1))
        available.append(np.stack(fold_counts,axis=1))
        choices.append(np.stack(fold_choices,axis=1))
        if not np.array_equal(metrics["semantic"][-1],raw_previous[ids]) or not np.array_equal(metrics["native"][-1],native_previous[ids]):
            raise ValueError("The two endpoints differ from the original per-sketch KD measurements")
    dest = p/f"measurement-target-{split}-part{part}.npz"
    np.savez_compressed(dest,query_ids=indices,labels=y[indices].numpy(),source=own[indices],diagnostic=np.concatenate(measured_stats),
                        scores_by_name=np.concatenate(fixed_rows),candidate_counts=np.concatenate(available),
                        selected=np.concatenate(choices),source_word_matches=np.concatenate(source_word_match),
                        infeasible=np.array(bad_total),fold=fold,code_sha=np.array(sha(Path(__file__))),
                        **{key:np.concatenate(v) for key,v in metrics.items()})
    print(json.dumps({"queries":len(indices),"sha256":sha(dest)}),flush=True)


def balanced_over_objects(values, ids, labels):
    physical = np.unique(ids)
    per_object = np.stack([values[ids==i].mean(0) for i in physical])
    _,first = np.unique(ids,return_index=True)
    classes = labels[first]
    return np.stack([per_object[classes==c].mean(0) for c in np.unique(classes)]).mean(0)


def merge(split):
    src = [np.load(p/f"measurement-target-{split}-part{j}.npz",allow_pickle=False) for j in (0,1)]
    code_hash = sha(Path(__file__))
    if any(part["code_sha"].item()!=code_hash for part in src) or not np.array_equal(src[0]["fold"],src[1]["fold"]):
        raise ValueError("Shard inputs or code differ")
    common = {"code_sha","infeasible","fold"}
    data = {k:np.concatenate([part[k] for part in src]) for k in src[0].files if k not in common}
    base = data["semantic"]
    labels = data["labels"]
    previous = json.loads((p/f"measurement-budget-{split}.json").read_bytes())
    if not np.array_equal(data["query_ids"],np.arange(previous["queries"])):
        raise ValueError("Missing unseen queries")
    fixed = data["scores_by_name"]
    if not np.array_equal(fixed[:,0],data["public_first"]):
        raise ValueError("Different scores for the same word")
    options = np.concatenate((base[:,None,:],fixed),axis=1)
    best = options[:,:,0].max(1)
    choose = np.where(options[:,:,0]==best[:,None],options[:,:,1],-np.inf).argmax(1)
    data["oracle_common_word_or_baseline"] = options[np.arange(len(labels)),choose]
    data["oracle_option"] = choose
    metrics = {k:(100*data[k].mean(0)).tolist() for k in (*MODES,"oracle_common_word_or_baseline")}
    if metrics["semantic"]!=previous["metric_rows"]["semantic"] or metrics["native"]!=previous["metric_rows"]["7_same_sketch"]:
        raise ValueError("Full KD differs from the verified endpoints")
    compare = {}
    for name in (*MODES[2:],"oracle_common_word_or_baseline"):
        compare[name+"_minus_semantic"] = pair_contrast(data[name],base,labels)
    for a,b in (("public_first","permuted_first"),("public_complement","public_full"),
                ("public_complement","public_measured"),("known_photo_name","public_first"),
                ("known_class_all","public_first"),("known_class_subjects","native")):
        compare[a+"_minus_"+b]=pair_contrast(data[a],data[b],labels)
    allclasses = json.loads((p/"classes.json").read_bytes())
    shared = set(allclasses["sketchy_1"]) & set(allclasses["sketchy_2"])
    private = np.array([allclasses[split][i] not in shared for i in labels])
    private_deltas = {k:(100*(data[k][private]-base[private]).mean(0)).tolist() for k in MODES[2:]}
    obs = data["diagnostic"]
    macro = balanced_over_objects(obs,data["source"],labels)
    means = obs.mean(0)
    def summarize(values):
        d = dict(zip(OBSERVATIONS,values.tolist(),strict=True))
        d["irreducible_fraction_of_native_sse"] = d["peer_variance"]/d["native_risk_for_random_peer"]
        d["within_half_mse_over_between_class_mse"] = d["two_class_halves_mse"]/d["rival_half_mse"]
        return d
    selection = data["selected"]
    counts = data["candidate_counts"]
    profiles = {}
    for j,k in enumerate(SELECTORS):
        selected = selection[:,:,j]
        profiles[k] = {"both_halves_same_name_percent":float(100*(selected[:,0]==selected[:,1]).mean()),
                       "first_nomination_percent":float(100*(selected==0).mean()),
                       "median_support_when_present":float(np.median(np.take_along_axis(counts,selected[:,:,None],axis=2)[np.take_along_axis(counts,selected[:,:,None],axis=2)>0]))}
    archive = p/f"measurement-target-{split}.npz"
    np.savez_compressed(archive,**data,fold=src[0]["fold"],diagnostic_columns=np.asarray(OBSERVATIONS))
    out={"split":split,"seed":SEED,"queries":len(labels),"gallery":len(src[0]["fold"]),
         "gallery_halves":np.bincount(src[0]["fold"]).tolist(), "subjects":len(np.unique(data["source"])),
         "metric_rows":metrics,"comparisons":compare,"private_classes":len(np.unique(labels[private])),"private_deltas":private_deltas,
         "repeatability_query_weighted":summarize(means),"repeatability_class_and_object_balanced":summarize(macro),
         "max_abs_risk_identity_error":float(np.max(np.abs(obs[:,0]+obs[:,1]-obs[:,2]))),
         "first_word_missing_one_or_both_halves_percent":float(100*(counts[:,:,0].min(1)==0).mean()),
         "any_of_eight_exists_both_halves_percent":float(100*(counts.min(1).max(1)>0).mean()),
         "source_sketch_same_top_word_percent":float(100*data["source_word_matches"].mean()),
         "selection":profiles,"infeasible_view_decodes":int(sum(int(part["infeasible"]) for part in src)),
         "conventions":"Means of unit RGB embeddings without renormalization. All candidate columns use profiles built on the opposite fold. Each labeled class profile excludes the query source. Benchmark labels only in evaluation and privileged/reference diagnostics.",
         "kd_sha256":sha(p/"kd_eval.py"),"code_sha256":code_hash,
         "decoder_sha256":sha(p/"semantic_measurement_budget.py"),"source_archive_sha256":previous["archive_sha256"],
         "archive_sha256":sha(archive)}
    (p/f"measurement-target-{split}.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps({"metrics":metrics,"noise":out["repeatability_query_weighted"]}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    parser.add_argument("part",choices=("0","1","merge"))
    args=parser.parse_args()
    if args.part=="merge":
        merge(args.split)
    else:
        run_part(args.split,int(args.part))

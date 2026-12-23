"""Separate probability mass, the seven nominated alternatives, and the other 593 names in full KD retrieval."""

import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from gain_budget import replay, sha
from geometry import p, read
from semantic_measurement_balance import components
from semantic_measurement_budget import SEED, ContrastSpace, as_unit, pair_contrast
from semantic_measurement_target import GroupTable, gallery_halves


SHARDS = {"sketchy_1":8, "sketchy_2":4}
SOURCES = ("self","public","subjects")
FACTOR_BITS = {"group_mass":4, "rival_composition":2, "outside_composition":1}
CELLS = tuple(f"f{i}" for i in range(8))
ORDINAL = ("raw_shell_new_order","raw_shell_new_shape","new_shell_new_order","new_shell_new_shape")
EXTRAS = (*ORDINAL,"direct_kl")


def factorize(posterior, words):
    prob = posterior.double()
    selected = prob.gather(1,words)
    remaining = prob.scatter(1,words,0.)
    head, rivals = selected[:,:1],selected[:,1:]
    rival_mass, other_mass = rivals.sum(1,keepdim=True),remaining.sum(1,keepdim=True)
    if min(rival_mass.min().item(),other_mass.min().item())<=0:
        raise ValueError("Both conditional distributions need positive mass")
    coarse = torch.cat((head,rival_mass,other_mass),dim=1)
    return coarse, rivals/rival_mass, remaining/other_mass


def compose(coarse, rival_conditional, other_conditional, words):
    prob = other_conditional*coarse[:,2:]
    selected = torch.cat((coarse[:,:1],rival_conditional*coarse[:,1:2]),dim=1)
    return prob.scatter(1,words,selected).float()


def ordered_with_shape(order_from, values_from):
    order = order_from.argsort(dim=1,descending=True,stable=True)
    values = values_from.sort(dim=1,descending=True,stable=True).values
    return torch.empty_like(values).scatter(1,order,values)


def direct_kl(raw_views, references, photo_text, words, scale):
    rival_ids = words[:,1:]
    t = photo_text[rival_ids].double()
    proposals = []
    for raw,ref in zip(raw_views,references,strict=True):
        observed = (t @ ref.unsqueeze(-1)).squeeze(-1)
        desired = (scale*observed).softmax(1)
        mass = raw.double().gather(1,rival_ids).sum(1,keepdim=True)
        proposals.append(raw.scatter(1,rival_ids,(mass*desired).float()))
    return (proposals[0]+proposals[1])/2


def evaluate_interventions(raw, changed, direct, words):
    old_g,old_u,old_v = factorize(raw,words)
    new_g,new_u,new_v = factorize(changed,words)
    if not torch.equal(compose(old_g,old_u,old_v,words),raw) or not torch.equal(compose(new_g,new_u,new_v,words),changed):
        raise ValueError("Factoring and recombining failed to reconstruct a float32 endpoint")
    parts = {}
    for mask in range(8):
        parts[f"f{mask}"] = compose(new_g if mask&4 else old_g,new_u if mask&2 else old_u,new_v if mask&1 else old_v,words)
    parts["f0"],parts["f7"] = raw,changed
    new_order = ordered_with_shape(new_u,old_u)
    new_shape = ordered_with_shape(old_u,new_u)
    if not torch.equal(new_order.sort(1).values,old_u.sort(1).values) or not torch.equal(new_shape.sort(1).values,new_u.sort(1).values):
        raise ValueError("The rank control changed the unordered set of seven probabilities")
    for prefix,g,v in (("raw_shell",old_g,old_v),("new_shell",new_g,new_v)):
        parts[prefix+"_new_order"] = compose(g,new_order,v,words)
        parts[prefix+"_new_shape"] = compose(g,new_shape,v,words)
    parts["direct_kl"] = direct
    altered = raw!=direct
    if altered.scatter(1,words[:,1:],False).any():
        raise ValueError("The direct update changed a word outside the rivals")
    stats = torch.stack((old_g[:,1],new_g[:,1],old_g[:,0],new_g[:,0],old_g[:,2],new_g[:,2],
                         (old_u.argmax(1)!=new_u.argmax(1)).double(),
                         -(old_u*old_u.log()).sum(1),-(new_u*new_u.log()).sum(1)),dim=1)
    return parts,stats.cpu().numpy()


@torch.inference_mode()
def score(split,part):
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(1)
    meta = torch.load(p/f"gain-budget-{split}.pt",map_location="cpu",weights_only=True)
    with np.load(p/f"measurement-balance-{split}.npz",allow_pickle=False) as old:
        expected = {"subjects":old["subjects_rivals"]}
    with np.load(p/f"rival-support-{split}.npz",allow_pickle=False) as old:
        expected.update(self=old["self_rivals"],public=old["public_rivals"])
        names = old["word_ids"]
    qi,gi = meta["query_ids"].numpy(),meta["gallery_ids"].numpy()
    y,gl = meta["query_labels"],meta["gallery_labels"]
    own = meta["source_ids_in_gallery"].numpy()
    _,image,_ = read("photo")
    _,sketches,flips = read("sketch")
    xbank,fbank,rgb = sketches[qi],flips[qi],image[gi]
    photo_u = normalize(rgb.double(),dim=1)
    drawing,photo = [torch.load(p/f"{key}.pt",weights_only=True).cuda() for key in ("drawing","photo")]
    model = torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt",map_location="cuda").eval()
    tau = float(model.logit_scale.exp())
    del model
    q0,q1 = [(tau*(u@drawing.T)).softmax(1) for u in (xbank,fbank)]
    qbank = (q0+q1)/2
    gallery = (tau*(rgb@photo.T)).softmax(1)
    mat = gallery.T.contiguous()
    fold = gallery_halves(gi)
    is_source = np.zeros(len(gi),dtype=bool)
    is_source[np.unique(own)] = True
    columns = [torch.as_tensor(np.flatnonzero(fold==i),device="cuda") for i in (0,1)]
    mats = [gallery[c].T.contiguous() for c in columns]
    gword = gallery.argmax(1).cpu()
    cpu_bank = photo_u.cpu()
    known = [GroupTable(cpu_bank,gl,(fold!=h)&is_source,int(gl.max())+1) for h in (0,1)]
    public = [GroupTable(cpu_bank,gword,fold!=h,601) for h in (0,1)]
    cutoff = 200 if split=="sketchy_2" else len(gl)
    levels = torch.linspace(.75,-.75,cutoff)
    feats = torch.stack((levels,(1-levels.square()).sqrt()),dim=1)
    vector = torch.tensor([[1.,0.]])
    blocks = np.array_split(np.arange((len(qi)+191)//192),SHARDS[split])[part]
    tables = {s:[] for s in SOURCES}
    stats = {s:[] for s in SOURCES}
    query_ids = []
    for block in blocks:
        ix = np.arange(192*block,min(len(qi),192*(block+1)))
        sl = slice(ix[0],ix[-1]+1)
        raw = qbank[sl]
        raw_views = (q0[sl],q1[sl])
        words = raw.argsort(dim=1,descending=True,stable=True)[:,:8]
        if not np.array_equal(words.cpu().numpy(),names[sl]):
            raise ValueError("Names changed before the intervention")
        x,nx = as_unit(xbank[sl])
        f,nf = as_unit(fbank[sl])
        views,lengths = (x,f),(nx,nf)
        space = ContrastSpace(words,drawing,photo)
        native_score = raw@mat
        def kd(scores):
            return replay(scores.topk(cutoff,dim=1).indices,y[sl],gl,split,vector,feats).numpy()
        raw_metric = kd(native_score)
        if not np.array_equal(raw_metric,meta["original_KD"]["semantic"][sl].numpy()):
            raise ValueError("Semantic Dot is not identical per query")
        def posterior_cases(refs,valid=None):
            changed,bad = components(space,views,lengths,refs,("rivals",),drawing,tau)
            if bad["rivals"]:
                raise ValueError("An archived feasible response became infeasible")
            changed = changed["rivals"]
            direct = direct_kl(raw_views,refs,photo,words,tau)
            if valid is not None:
                changed = torch.where(valid[:,None],changed,raw)
                direct = torch.where(valid[:,None],direct,raw)
            return evaluate_interventions(raw,changed,direct,words)
        for source in SOURCES:
            if source=="self":
                pq,props = posterior_cases(views)
                rows = [raw_metric]+[kd(pq[key]@mat) for key in (*CELLS[1:],*EXTRAS)]
                avg_props = props
            else:
                score_cells = {key:torch.empty_like(native_score) for key in (*CELLS[1:],*EXTRAS)}
                avg_props = 0.
                for h,col in enumerate(columns):
                    if source=="public":
                        center = public[h].means[words[:,0]]
                        have = public[h].counts[words[:,0]]>0
                    else:
                        remove = torch.as_tensor(fold[own[sl]]!=h,device="cuda")
                        center,count = known[h].excluding_source(y[sl].cuda(),photo_u[own[sl]],remove)
                        have = count>0
                    pq,props = posterior_cases((center,center),have)
                    avg_props = avg_props + len(col)/len(gi)*props
                    for key,scores in score_cells.items():
                        scores[:,col] = torch.where(have[:,None],pq[key]@mats[h],native_score[:,col])
                rows = [raw_metric]+[kd(score_cells[key]) for key in (*CELLS[1:],*EXTRAS)]
            if not np.array_equal(rows[7],expected[source][sl]):
                raise ValueError("The corrected per-query endpoint changed for "+source)
            tables[source].append(np.stack(rows,axis=1))
            stats[source].append(avg_props)
        query_ids.append(ix)
    dest = p/f"rival-attribution-{split}-part{part}.npz"
    np.savez_compressed(dest,query_ids=np.concatenate(query_ids),code_sha=np.array(sha(Path(__file__))),
                        **{key:np.concatenate(v) for key,v in tables.items()},
                        **{"detail_"+key:np.concatenate(v) for key,v in stats.items()})
    print(json.dumps({"n":sum(map(len,query_ids)),"sha256":sha(dest)}),flush=True)


def three_way(rows):
    effects = {}
    for key,bit in FACTOR_BITS.items():
        increments = []
        for order in permutations(FACTOR_BITS.values()):
            offset = sum(order[:order.index(bit)])
            increments.append(rows[:,offset|bit]-rows[:,offset])
        effects[key] = np.mean(increments,axis=0)
    if not np.allclose(sum(effects.values()),rows[:,7]-rows[:,0],atol=1e-12,rtol=0):
        raise ValueError("Factor attribution does not sum to the full delta")
    return effects


def two_way(raw,order,shape,both):
    order_effect = ((order-raw)+(both-shape))/2
    shape_effect = ((shape-raw)+(both-order))/2
    if not np.allclose(order_effect+shape_effect,both-raw,atol=1e-12,rtol=0):
        raise ValueError("Ordinal attribution does not reconstruct the effect")
    return order_effect,shape_effect


def merge(split):
    pieces = [np.load(p/f"rival-attribution-{split}-part{i}.npz",allow_pickle=False) for i in range(SHARDS[split])]
    code=sha(Path(__file__))
    if any(part["code_sha"].item()!=code for part in pieces):
        raise ValueError("Shards belong to different revisions")
    data = {k:np.concatenate([piece[k] for piece in pieces]) for k in pieces[0].files if k!="code_sha"}
    meta = torch.load(p/f"gain-budget-{split}.pt",map_location="cpu",weights_only=True)
    labels = meta["query_labels"].numpy()
    if not np.array_equal(data["query_ids"],np.arange(len(labels))):
        raise ValueError("The full official split was not scored")
    classes = json.loads((p/"classes.json").read_bytes())
    shared = set(classes["sketchy_1"]) & set(classes["sketchy_2"])
    only = np.array([classes[split][i] not in shared for i in labels])
    results = {}
    keys = list(CELLS+EXTRAS)
    for source in SOURCES:
        rows=data[source]
        vals={k:rows[:,i] for i,k in enumerate(keys)}
        base=vals["f0"]
        zeros=np.zeros_like(base)
        effects=three_way(rows)
        ranks={}
        for shell,a,b in (("raw_shell","f0","f2"),("new_shell","f5","f7")):
            order,shape=two_way(vals[a],vals[shell+"_new_order"],vals[shell+"_new_shape"],vals[b])
            ranks[shell]={"order":pair_contrast(order,zeros,labels),"shape":pair_contrast(shape,zeros,labels)}
        results[source]={"metrics":{k:(100*v.mean(0)).tolist() for k,v in vals.items()},
                         "paired":{k:pair_contrast(vals[k],base,labels) for k in ("f2","f4","f1","f5","f7","direct_kl","raw_shell_new_order","raw_shell_new_shape")},
                         "contributions":{k:pair_contrast(v,zeros,labels) for k,v in effects.items()},
                         "private_class_deltas":{k:(100*(vals[k][only]-base[only]).mean(0)).tolist() for k in ("f2","f5","f7","direct_kl")},
                         "rival_order_vs_shape":ranks,"average_query_properties":data["detail_"+source].mean(0).tolist()}
    archive=p/f"rival-attribution-{split}.npz"
    np.savez_compressed(archive,**data,labels=labels,cell_names=np.array(keys))
    out={"split":split,"seed":SEED,"queries":len(labels),"gallery":len(meta["gallery_ids"]),"sources":results,
         "factor_bits":FACTOR_BITS,"cell_order":keys,
         "property_order":["raw_rival_mass","changed_rival_mass","raw_head","changed_head","raw_tail","changed_tail",
                           "rival_argmax_changed","raw_conditional_entropy_nats","changed_conditional_entropy_nats"],
         "code_sha256":code,"archive_sha256":sha(archive),"kd_sha256":sha(p/"kd_eval.py"),
         "balance_sha256":sha(p/f"measurement-balance-{split}.npz"),"support_sha256":sha(p/f"rival-support-{split}.npz"),
         "component_code_sha256":sha(p/"semantic_measurement_balance.py")}
    (p/f"rival-attribution-{split}.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps({k:{n:v["metrics"][n] for n in ("f0","f2","f5","f7","direct_kl")} for k,v in results.items()}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=tuple(SHARDS))
    parser.add_argument("part")
    args=parser.parse_args()
    if args.part=="merge":
        merge(args.split)
    else:
        part=int(args.part)
        if not 0<=part<SHARDS[args.split]:
            raise ValueError("Invalid partition")
        score(args.split,part)

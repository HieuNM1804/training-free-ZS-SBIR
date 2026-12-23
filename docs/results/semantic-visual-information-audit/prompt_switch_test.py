"""Measure paired prompt switching on fixed true/foil retrieval errors without a new ranking."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch
from tokenizers.models import BPE
from torch.nn.functional import normalize

from gain_budget import all_paths, sha
from geometry import neighbors, p, read


def same_article_text(clip, cached_drawing, cached_photo):
    vocab = json.loads((p / "vocab.json").read_bytes())
    parts = (p / "merges.txt").read_text().splitlines()[1:]
    tokenizer = BPE(vocab, [tuple(s.split()) for s in parts if s], end_of_word_suffix="</w>")
    names = json.loads((p / "words.json").read_bytes())
    if not all(w.isascii() for w in names) or len(names) != 601:
        raise ValueError("Expected the existing 601 ASCII public names")
    def encode(fmt):
        ids = torch.zeros((len(names),77), dtype=torch.long, device="cuda")
        for i, w in enumerate(names):
            tokens = re.findall(r"'s|'t|'re|'ve|'m|'ll|'d|[a-z]+|[0-9]|[^\sa-z0-9]+", fmt.format(w).lower())
            seq = [49406] + [a.id for word in tokens for a in tokenizer.tokenize(word)] + [49407]
            ids[i,:len(seq)] = torch.as_tensor(seq)
        return normalize(torch.cat([clip.encode_text(z).float() for z in ids.split(96)]), dim=1)
    for fmt, ref in (("a drawing of a {}.",cached_drawing),("a photo of the {}.",cached_photo)):
        if (encode(fmt)-ref).abs().max().item() > 1e-5:
            raise ValueError(f"Offline BPE did not reproduce the cached text bank for {fmt}")
    return encode("a photo of a {}.")


def outcomes(diff):
    return (diff > 1e-12).double() + .5 * (diff.abs()<=1e-12).double()


def first_boundary(q, bank, own, truth, labels):
    result = []
    for i in range(0, len(q), 128):
        sl = slice(i,i+128)
        scores = q[sl] @ bank.T
        scores.scatter_(1,own[sl,None],-torch.inf)
        top, ids = scores.topk(200)
        hit = labels[ids] == truth[sl,None]
        cross = (hit[:,:-1] != hit[:,1:]) & (top[:,:-1] > top[:,1:])
        keep = cross.any(1).nonzero().flatten()
        k = cross[keep].int().argmax(1)
        correct_first = hit[keep,k].long()
        pos = ids[keep,k+1-correct_first]
        neg = ids[keep,k+correct_first]
        result.append(torch.stack((keep+i,pos,neg,correct_first,k+1),1))
    return torch.cat(result)


def two_tables(ls, lp, donor_ix, choice, weight):
    # Shapes after word selection are [batch, candidate, donor, question].
    u, v = choice
    def votes(logits):
        a = logits[donor_ix]
        uu = u[:,None,None,:].expand(-1,2,a.shape[2],-1)
        vv = v[:,None,None,:].expand_as(uu)
        # A tied pair favors the lower vocabulary index consistently in both readings.
        l, r = a.gather(3,uu),a.gather(3,vv)
        return ((l > r) | ((l==r) & (uu<vv))).double()
    a,b = votes(ls),votes(lp)
    w = weight[...,None]
    ma,mb = (w*a).sum(2),(w*b).sum(2)
    independent = ma*(1-mb)+(1-ma)*mb
    paired = (w*(a!=b)).sum(2)
    return paired, independent


def heldout_question(panel, donor_ix, fold, valid, probs, ls, lp):
    usable = valid & (fold[donor_ix] == panel)
    if usable.sum(2).min().item() < 4:
        raise ValueError("Too few reference photographs in one arm")
    weight = usable.double()/usable.sum(2,keepdim=True)
    pooled = ((weight[...,None]*probs[donor_ix]).sum(2)).mean(1)
    names = pooled.argsort(dim=1,descending=True,stable=True)[:,:8].sort(1).values
    ij = torch.triu_indices(8,8,1,device="cuda")
    u,v = names[:,ij[0]],names[:,ij[1]]
    paired, null = two_tables(ls,lp,donor_ix,(u,v),weight)
    effect = (paired-null)[:,0] - (paired-null)[:,1]
    j = effect.abs().argmax(1,keepdim=True)
    return (u.gather(1,j),v.gather(1,j)), effect.gather(1,j).flatten()


def foreign_rates(words, sd, sp, truth, own, nclass):
    # Average redraws within physical sources, then weight source objects equally in each class.
    src_n = own.bincount(minlength=int(own.max())+1)[own].double()
    wc = (truth[None]==torch.arange(nclass,device="cuda")[:,None]).double()/src_n[None]
    wc /= wc.sum(1,keepdim=True)
    out = []
    for pair in words.split(256):
        u,v = pair.T
        a = (sd[:,u] > sd[:,v]) | ((sd[:,u]==sd[:,v]) & (u<v))
        b = (sp[:,u] > sp[:,v]) | ((sp[:,u]==sp[:,v]) & (u<v))
        out.append(wc @ (a!=b).double())
    return torch.cat(out,1)


def collect_group(records, allowed, seed=42):
    # Each source has one vote within class and original-order stratum.
    arr = np.full((len(allowed),2,6),np.nan)
    for i,cls in enumerate(allowed):
        for order in (0,1):
            ix = (records[:,1]==cls) & (records[:,2]==order)
            if not ix.any():
                continue
            z = records[ix]
            subj, inv, count = np.unique(z[:,0].astype(int),return_inverse=True,return_counts=True)
            arr[i,order] = (z[:,3:]/count[inv,None]).sum(0)/len(subj)
    draws = np.random.default_rng(seed).integers(len(allowed),size=(10000,len(allowed)))
    def means(a, axis):
        n = np.isfinite(a).sum(axis)
        if (n==0).any():
            raise ValueError("No source for a hard-order stratum")
        return np.nansum(a,axis=axis)/n
    center = means(arr,0).mean(0)
    boot = means(arr[draws],1).mean(1)
    def delta(v):
        return np.stack((v[...,0],v[...,1],v[...,2],v[...,1]-v[...,2],
                         (v[...,1]-v[...,2])-(v[...,3]-v[...,4]),v[...,5]), axis=-1)
    point = delta(center)
    lo,hi = np.quantile(delta(boot),[.025,.975],axis=0)
    keys = ("gallery_replication","true_joint","independent","joint_minus_independent","extra_from_query","sketch_switch_rate")
    return {k:[float(point[j]),float(lo[j]),float(hi[j])] for j,k in enumerate(keys)}


@torch.inference_mode()
def main(split):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    splits = json.loads((p/"classes.json").read_bytes())
    cls = splits[split]
    ref = torch.load(p/f"gain-budget-{split}.pt",weights_only=True,map_location="cpu")
    truth, labels = ref["query_labels"].cuda(), ref["gallery_labels"].cuda()
    own = ref["source_ids_in_gallery"].cuda()
    gn, v, _ = read("photo")
    sn, x, flip = read("sketch")
    qi,gi = ref["query_ids"].tolist(), ref["gallery_ids"].tolist()
    if [gn[i] for i in gi]!=[cls[j] for j in labels.tolist()] or [sn[i] for i in qi]!=[cls[j] for j in truth.tolist()]:
        raise ValueError("Split does not match reference cache")
    v, x, flip = v[gi],x[qi],flip[qi]
    draw = torch.load(p/"drawing.pt",weights_only=True).cuda()
    photo = torch.load(p/"photo.pt",weights_only=True).cuda()
    clip = torch.jit.load("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt",map_location="cuda").eval()
    tau = float(clip.logit_scale.exp())
    photo_a = same_article_text(clip,draw,photo)
    del clip
    sd,sp = x@draw.T, x@photo_a.T
    ld,lp = v@draw.T, v@photo_a.T
    q = ((tau*sd).softmax(1)+(tau*(flip@draw.T)).softmax(1))/2
    bank = (tau*(v@photo.T)).softmax(1)
    probs = ((tau*ld).softmax(1)+(tau*lp).softmax(1))/2
    table = first_boundary(q,bank,own,truth,labels)
    neighbors64 = neighbors(v)
    paths = all_paths("photo")
    fold = torch.tensor([hashlib.sha256(("42/"+Path(paths[i]).parent.name+"/"+Path(paths[i]).stem).encode()).digest()[0]%2
                         for i in gi],device="cuda")
    measures, word_ids = [],[]
    for batch in table.split(40):
        ix,pos,neg = batch[:,:3].T
        donors = neighbors64[torch.stack((pos,neg),1)]
        valid = (donors!=pos[:,None,None]) & (donors!=neg[:,None,None]) & (donors!=own[ix,None,None])
        values,questions = [],[]
        for fold_id in (0,1):
            uv, discovery = heldout_question(fold_id,donors,fold,valid,probs,ld,lp)
            mask = valid & (fold[donors] != fold_id)
            weight = mask.double()/mask.sum(2,keepdim=True)
            paired,null = two_tables(ld,lp,donors,uv,weight)
            gap,ngap = (paired[:,0]-paired[:,1]).flatten(),(null[:,0]-null[:,1]).flatten()
            u,vv = [a.flatten() for a in uv]
            va = (sd[ix,u]>sd[ix,vv]) | ((sd[ix,u]==sd[ix,vv]) & (u<vv))
            vb = (sp[ix,u]>sp[ix,vv]) | ((sp[ix,u]==sp[ix,vv]) & (u<vv))
            switch = (va!=vb).double()
            sign = 2*switch-1
            values.append(torch.stack((outcomes(discovery*(gap-ngap)),outcomes(sign*gap),outcomes(sign*ngap),
                                       outcomes(gap),outcomes(ngap),switch),1))
            questions.append(torch.stack((u,vv),1))
        measures.append(torch.stack(values,1))
        word_ids.append(torch.stack(questions,1))
    m = torch.cat(measures)
    words = torch.cat(word_ids)
    unique, inv = words.reshape(-1,2).unique(dim=0,return_inverse=True)
    foreign = foreign_rates(unique,sd,sp,truth,own,len(cls))
    qid, _, foe, order, _ = table.T
    inv = inv.reshape(len(table),2)
    foreign_prob = (foreign.sum(0)[inv]-foreign[truth[qid,None],inv]-foreign[labels[foe,None],inv])/(len(cls)-2)
    m[:,:,3:5] = foreign_prob[:,:,None]*m[:,:,3:5] + (1-foreign_prob[:,:,None])*(1-m[:,:,3:5])
    full = torch.cat((own[qid,None],truth[qid,None],order[:,None],m.mean(1)),1).cpu().numpy()
    shared = set(splits["sketchy_1"]) & set(splits["sketchy_2"])
    all_stats = collect_group(full,list(range(len(cls))))
    private = collect_group(full,[i for i,c in enumerate(cls) if c not in shared])
    archive = p/f"prompt-switch-{split}.npz"
    np.savez_compressed(archive,fixed_pairs=table.cpu().numpy(),noun_pairs=words.cpu().numpy(),
                        per_fold=m.cpu().numpy(),foreign_rate=foreign_prob.cpu().numpy(),by_source=full)
    passed = (all_stats["gallery_replication"][1]>.5 and all_stats["true_joint"][1]>.5
              and all_stats["joint_minus_independent"][1]>0 and all_stats["extra_from_query"][1]>0
              and private["joint_minus_independent"][0]>0)
    out = {"split":split,"seed":42,"queries":len(q),"gallery":len(bank),"eligible":len(table),
           "eligible_sources":len(np.unique(full[:,0])),"class_count":len(cls),"all":all_stats,"private":private,
           "predeclared_pass_on_split":bool(passed),"code_sha256":sha(Path(__file__)),"archive_sha256":sha(archive)}
    (p/f"prompt-switch-{split}.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    main(parser.parse_args().split)

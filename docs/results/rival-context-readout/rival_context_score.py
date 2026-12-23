"""Score pre-registered real-image interventions against the original full KD-SBIR rankings."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from gain_budget import replay, sha
from geometry import p, read
from rival_context_readout import RivalDecoder, demix_visual_output
from rival_context_encode import ARMS, BATCH, PARTS, stable_draw
from rival_image_cache import SHARED, WEIGHTS, configure
from semantic_measurement_budget import pair_contrast
from semantic_measurement_target import gallery_halves


def direct_replacement(raw_views, words, photo_text, readings, scale):
    ids=words[:,1:]
    texts=photo_text[ids].double()
    logit=readings.double()@texts.mT
    ratios=(scale*logit).softmax(dim=2)
    original=raw_views.gather(2,ids[:,None].expand(-1,2,-1))
    mass=original.double().sum(dim=2,keepdim=True)
    return raw_views.scatter(2,ids[:,None].expand(-1,2,-1),(mass*ratios).float()).mean(1)


def all_name_posterior(readings, drawing, scale):
    return torch.stack([(scale*(readings[:,v].float()@drawing.T)).softmax(1) for v in range(2)],1).mean(1)


def two_fold_scores(posteriors, half_cols, half_mat, reference_fold, own_reference, full):
    batch=len(posteriors[0])
    width=sum(len(col) for col in half_cols)
    if reference_fold is None:
        out=torch.empty((batch,width),device=posteriors[0].device)
        for h,col in enumerate(half_cols):
            out[:,col]=posteriors[1-h]@half_mat[h]
        return out
    side=reference_fold.long()
    paired=torch.stack(posteriors,dim=1)
    row=torch.arange(batch,device=side.device)
    prob=paired[row,side]
    out=prob@full
    # The very image used to read the sketch cannot provide evidence for its own candidacy.
    self_image=own_reference[row,side]
    independent=paired[row,1-side]
    other_score=(independent*full.T[self_image]).sum(1)
    out[row,self_image]=other_score
    return out


def centered(values):
    return values-values.mean(dim=-1,keepdim=True)


def evidence_statistics(reads, true_mean, foil_mean, photo_words, native):
    values=centered(reads.double()@photo_words.mT).mean(1)
    good=centered((photo_words@true_mean[:,:,None]).squeeze(-1))
    bad=centered((photo_words@foil_mean[:,:,None]).squeeze(-1))
    err=(values-good).square().mean(1)
    separation=(values-bad).square().mean(1)-err
    native_value=centered(native.double()@photo_words.mT).mean(1)
    effect=values-native_value
    return torch.stack((err,separation,(separation>0).double()),dim=1),effect


@torch.inference_mode()
def score(split,part,alpha):
    configure()
    stamp=f"a{round(100*alpha):02d}"
    source_file=p/f"rival-real-{split}-{stamp}-part{part}.pt"
    enc=torch.load(source_file,map_location="cpu",weights_only=True)
    if enc["alpha"]!=alpha or enc["split"]!=split or enc["part"]!=part or enc["arms"]!=list(ARMS):
        raise ValueError("Mismatched image readout or configuration")
    core=sha(p/"rival_context_readout.py")
    if enc["core_sha"]!=core:
        raise ValueError("Reference selection and decoder belong to different revisions")
    meta=torch.load(p/f"gain-budget-{split}.pt",map_location="cpu",weights_only=True)
    qi,gi=meta["query_ids"].numpy(),meta["gallery_ids"].numpy()
    labels,y=meta["gallery_labels"],meta["query_labels"]
    source=meta["source_ids_in_gallery"].numpy()
    fold=gallery_halves(gi)
    half_cols=[torch.as_tensor(np.flatnonzero(fold==h),device="cuda") for h in (0,1)]
    with np.load(p/f"measurement-budget-{split}.npz",allow_pickle=False) as old:
        foil_ids=old["foil_winning_id"]
    with np.load(p/f"rival-support-{split}.npz",allow_pickle=False) as old:
        expected_native=old["self_rivals"]
    xraw=np.load(SHARED/"sketch-raw.npy",mmap_mode="r")
    fraw=np.load(SHARED/"sketch-flip.npy",mmap_mode="r")
    praw=np.load(SHARED/"photo-raw.npy",mmap_mode="r")
    _,sk,skf=read("sketch")
    _,images,_=read("photo")
    xs,fs,images=sk[qi],skf[qi],images[gi]
    iunit=normalize(images.double(),dim=1)
    model=torch.jit.load(str(WEIGHTS),map_location="cuda").eval()
    tau=float(model.logit_scale.exp())
    del model
    drawing,photo=[torch.load(p/f"{n}.pt",weights_only=True).cuda() for n in ("drawing","photo")]
    q0,q1=[(tau*(sx@drawing.T)).softmax(1) for sx in (xs,fs)]
    bank=(tau*(images@photo.T)).softmax(1)
    full=bank.T.contiguous()
    half_mat=[bank[col].T.contiguous() for col in half_cols]
    known_source=np.unique(source)
    folds=np.stack([fold[known_source]==h for h in (0,1)])
    groups=[]
    for h in (0,1):
        ids=known_source[folds[h]]
        sums=torch.stack([iunit[ids[labels.numpy()[ids]==c]].sum(0) for c in range(int(labels.max())+1)])
        counts=torch.as_tensor(np.bincount(labels.numpy()[ids],minlength=len(sums)),device="cuda")
        groups.append((sums,counts))
    qids=enc["query_ids"].numpy()
    topk=200 if split=="sketchy_2" else len(gi)
    levels=torch.linspace(.75,-.75,topk)
    feats=torch.stack((levels,(1-levels.square()).sqrt()),dim=1)
    vector=torch.tensor([[1.,0.]])
    metrics,diagnostics,agreement={}, {}, {}
    clipped={}
    delta_native=[]
    for offset in range(0,len(qids),BATCH):
        sl=slice(offset,min(offset+BATCH,len(qids)))
        ids=qids[sl]
        words=enc["words"][sl].cuda()
        native_views=torch.stack((xs[ids],fs[ids]),dim=1)
        native_units=normalize(native_views.double(),dim=2)
        raw_views=torch.stack((q0[ids],q1[ids]),dim=1)
        raw_p=raw_views.mean(1)
        if not torch.equal(raw_p.argsort(dim=1,descending=True,stable=True)[:,:8],words):
            raise ValueError("The sketch queries nominated different words at encoding and scoring")
        decoder=RivalDecoder(native_views,words,drawing,photo,tau)
        native_prob,bad=decoder.posterior(native_units)
        if bad.any():
            raise ValueError("The affine readout should be feasible")
        anchor=enc["anchors"][sl].cuda()
        if any(np.any(fold[anchor[:,h].cpu().numpy()]!=h) for h in (0,1)):
            raise ValueError("Mixed reference from incorrect half-gallery")
        q_raw=torch.from_numpy(np.stack((xraw[qi[ids]],fraw[qi[ids]]),axis=1)).cuda()
        a_raw=torch.from_numpy(praw[gi[enc["anchors"][sl].numpy()]]).cuda()
        mixed=enc["mixed"][sl].cuda()
        p_by_arm={}
        signals={}
        diag_rows={}
        truth=y[ids].cuda()
        foil=labels[foil_ids[ids]].cuda()
        for h in (0,1):
            sums,counts=groups[1-h]
            own=source[ids]
            subtract=torch.as_tensor(fold[own]==1-h,device="cuda")
            target=(sums[truth]-subtract[:,None]*iunit[own])/(counts[truth]-subtract.long())[:,None]
            rival=sums[foil]/counts[foil,None]
            texts=photo[words[:,1:]].double()
            def record(name,readings):
                stats,effect=evidence_statistics(readings,target,rival,texts,native_units)
                diag_rows.setdefault(name,[]).append(stats)
                signals.setdefault(name,[]).append(effect)
            record("native",native_units)
            for arm,key in enumerate(ARMS):
                ref=a_raw[:,h,arm,None,:].expand(-1,2,-1)
                readings=demix_visual_output(mixed[:,h,arm],ref,q_raw,alpha)
                posterior,bad=decoder.posterior(readings)
                clipped[key]=clipped.get(key,0)+int(bad.sum())
                p_by_arm.setdefault(key,[]).append(posterior)
                record(key,readings)
                if key in ("designed","random"):
                    p_by_arm.setdefault(key+"_direct",[]).append(direct_replacement(raw_views,words,photo,readings,tau))
                    p_by_arm.setdefault(key+"_mio601",[]).append(all_name_posterior(readings,drawing,tau))
                if key=="designed":
                    for tag,ctrl in (("reference",normalize(ref.double(),dim=2)),("uncorrected_mix",normalize(mixed[:,h,arm].double(),dim=2))):
                        pp,cbad=decoder.posterior(ctrl)
                        clipped[tag]=clipped.get(tag,0)+int(cbad.sum())
                        p_by_arm.setdefault(tag,[]).append(pp)
                        record(tag,ctrl)
        selected=enc["floor"][sl,:,0].argmax(1).cuda()
        random_split=torch.as_tensor(stable_draw(words.cpu().numpy(),2,len(gi))>=len(half_cols[0]),device="cuda")
        def evaluate(name,scores):
            order=scores.topk(topk,dim=1).indices
            vals=replay(order,y[ids],labels,split,vector,feats).numpy()
            metrics.setdefault(name,[]).append(vals)
            return vals
        raw_metric=evaluate("semantic",raw_p@full)
        if not np.array_equal(raw_metric,meta["original_KD"]["semantic"][ids].numpy()):
            raise ValueError("Official per-query KD baseline did not reproduce")
        affine=evaluate("native_rivals",native_prob@full)
        delta_native.append(np.abs(affine-expected_native[ids]))
        for name,pp in p_by_arm.items():
            source_arm=1 if name.startswith("random") else 2 if name=="mass_matched" else 0
            own_ref=anchor[:,:,source_arm]
            evaluate("cross_"+name,two_fold_scores(pp,half_cols,half_mat,None,own_ref,full))
            if name in ("designed","random","mass_matched","designed_direct","random_direct"):
                choose=random_split if source_arm==1 else selected
                evaluate("single_"+name,two_fold_scores(pp,half_cols,half_mat,choose,own_ref,full))
        for name,values in diag_rows.items():
            diagnostics.setdefault(name,[]).append(torch.stack(values,1).cpu().numpy())
        for name in signals:
            if name!="native":
                e1,e2=signals[name]
                cosine=torch.nn.functional.cosine_similarity(e1,e2,dim=1,eps=1e-14)
                agreement.setdefault(name,[]).append(cosine.cpu().numpy())
    output=p/f"rival-real-score-{split}-{stamp}-part{part}.npz"
    np.savez_compressed(output,query_ids=qids,labels=y[qids].numpy(),native_error=np.concatenate(delta_native),
                        **{n:np.concatenate(v) for n,v in metrics.items()},**{"diag_"+n:np.concatenate(v) for n,v in diagnostics.items()},
                        **{"agreement_"+n:np.concatenate(v) for n,v in agreement.items()},
                        words=enc["words"].numpy(),anchors=enc["anchors"].numpy(),floor=enc["floor"].numpy(),mass=enc["mass"].numpy(),
                        clipped_json=np.array(json.dumps(clipped)),time_reads=np.array([enc["encoder_seconds"],enc["image_reads"]]),
                        score_code=np.array(sha(Path(__file__))),encode_code=np.array(enc["script_sha"]),core_sha=np.array(core))
    print(json.dumps({"queries":len(qids),"sha256":sha(output),"affine_max_error":float(np.concatenate(delta_native).max())}),flush=True)


def merge(split,alpha):
    stamp=f"a{round(100*alpha):02d}"
    shards=[np.load(p/f"rival-real-score-{split}-{stamp}-part{k}.npz",allow_pickle=False) for k in range(PARTS)]
    fixed={"clipped_json","time_reads","score_code","encode_code","core_sha"}
    for key,file in (("score_code",Path(__file__)),("encode_code",p/"rival_context_encode.py"),("core_sha",p/"rival_context_readout.py")):
        if any(part[key].item()!=sha(file) for part in shards):
            raise ValueError("Shard revision mismatch for "+key)
    data={k:np.concatenate([part[k] for part in shards]) for k in shards[0].files if k not in fixed}
    old=json.loads((p/f"rival-support-{split}.json").read_bytes())
    if not np.array_equal(data["query_ids"],np.arange(old["queries"])):
        raise ValueError("Full unseen split was not scored")
    extract=[k for k in data if k in ("semantic","native_rivals") or k.startswith(("single_","cross_"))]
    means={k:(100*data[k].mean(axis=0)).tolist() for k in extract}
    if means["semantic"]!=old["metric_rows"]["semantic"] or data["native_error"].max()>5e-4:
        raise ValueError("Baseline or affine control differed materially")
    labels=data["labels"]
    comparisons={}
    for a,b in (("single_designed","semantic"),("single_designed","single_random"),("cross_designed","semantic"),
                ("cross_designed","cross_random"),("cross_designed","cross_mass_matched"),("cross_designed","cross_reference"),
                ("cross_designed","cross_uncorrected_mix"),("cross_designed","native_rivals"),
                ("cross_designed_direct","cross_random_direct"),("cross_designed_mio601","cross_random_mio601")):
        comparisons[a+"_minus_"+b]=pair_contrast(data[a],data[b],labels)
    diag={k[5:]:v.mean((0,1)).tolist() for k,v in data.items() if k.startswith("diag_")}
    corr={k[10:]:float(v.mean()) for k,v in data.items() if k.startswith("agreement_")}
    classes=json.loads((p/"classes.json").read_bytes())
    shared=set(classes["sketchy_1"])&set(classes["sketchy_2"])
    private=np.array([classes[split][i] not in shared for i in labels])
    clipped=[json.loads(v["clipped_json"].item()) for v in shards]
    archive=p/f"rival-real-score-{split}-{stamp}.npz"
    np.savez_compressed(archive,**data)
    report={"split":split,"seed":42,"alpha":alpha,"queries":len(labels),"gallery":old["gallery"],"metric_rows":means,
            "comparisons":comparisons,"diag_order":["MSE to independent same-class-photo mean","rival MSE minus target MSE","fraction closer to target"],
            "diagnostic_means":diag,"effect_agreement_independent_references":corr,
            "private_gains_designed":(100*(data["cross_designed"][private]-data["semantic"][private]).mean(0)).tolist(),
            "affine_check_max_per_query":float(data["native_error"].max()),"affine_mean_absolute_percent":(100*data["native_error"].mean(0)).tolist(),
            "clipped_view_count":{k:sum(part[k] for part in clipped) for k in clipped[0]},
            "anchor_mass_mean":data["mass"].mean((0,1),dtype=np.float64).tolist(),"anchor_floor_mean":data["floor"].mean((0,1),dtype=np.float64).tolist(),
            "encoder_wall_per_shard_sec":[float(s["time_reads"][0]) for s in shards],"real_mixed_image_reads":int(sum(s["time_reads"][1] for s in shards)),
            "core_sha256":sha(p/"rival_context_readout.py"),"encoder_sha256":sha(p/"rival_context_encode.py"),"scorer_sha256":sha(Path(__file__)),
            "cache_code_sha256":sha(p/"rival_image_cache.py"),"kd_sha256":sha(p/"kd_eval.py"),"archive_sha256":sha(archive),
            "reference_native_cache":[json.loads((SHARED/f"ready-{i}.json").read_bytes()) for i in range(4)]}
    (p/f"rival-real-score-{split}-{stamp}.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(means),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("split",choices=("sketchy_1","sketchy_2"))
    cli.add_argument("part",choices=("0","1","merge"))
    cli.add_argument("--alpha",default=.5,type=float)
    arg=cli.parse_args()
    if arg.part=="merge":
        merge(arg.split,arg.alpha)
    else:
        score(arg.split,int(arg.part),arg.alpha)

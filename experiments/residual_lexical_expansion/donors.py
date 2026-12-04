"""Matched-photo interventions on the two components of the sketch. Diagnosis only."""
from pathlib import Path
import hashlib
import json
import re

import torch

import reference_query as reference
from diagnostics import per_query_metrics
from public_tasks import source_geometry
from expansion import exchange, frame, readout, synthesize


def ordered_paths(split, role, manifest):
    group='tuberlin' if split=='tuberlin' else 'sketchy'
    classes=set(json.loads((reference.P/'sketchy/classes.json').read_text())[split])
    paths=[]
    for shard in range(4):
        names,_,extra=torch.load(reference.P/group/f'tu-{role}-{shard}.pt',map_location='cpu',weights_only=True)
        assert extra is None
        paths.extend(n for n in names if Path(n).parent.name in classes)
    assert len(paths)==len(set(paths))==manifest[role]['count']
    assert hashlib.sha256('\n'.join(paths).encode()).hexdigest()==manifest[role]['path_sha256']
    return paths


def hash_value(key):
    return int.from_bytes(hashlib.sha256(key.encode()).digest(),'big')


def sample_donors(split, coverage, labels, target):
    sketches=ordered_paths(split,'sketch',coverage)
    photo=ordered_paths(split,'photo',coverage)
    order=sorted(range(len(sketches)),key=lambda i:hash_value(f'residual-lexical:{split}:{sketches[i]}'))
    skipped=0
    if split=='tuberlin':
        selected=order[:512]
        pairs={}
    else:
        lookup={}
        for i,name in enumerate(photo):
            path=Path(name)
            lookup.setdefault((path.parent.name,path.stem),[]).append(i)
        selected,matched,used=[],[],set()
        for i in order:
            path=Path(sketches[i])
            source=lookup.get((path.parent.name,re.sub(r'-[0-9]+$','',path.stem)),[])
            if len(source)!=1:
                skipped+=1
                continue
            p=source[0]
            if p in used:continue
            used.add(p);selected.append(i);matched.append(p)
            if len(selected)==512:break
        assert len(used)==len(selected)==512
        pairs={'paired':torch.tensor(matched)}
    same,wrong=[],[]
    for pos,i in enumerate(selected):
        c=labels[i]
        good=(target==c).nonzero().flatten().tolist()
        if 'paired' in pairs:
            original=int(pairs['paired'][pos])
            assert target[original]==c
            good=[j for j in good if j!=original]
        bad=(target!=c).nonzero().flatten().tolist()
        same.append(good[hash_value('same:'+sketches[i]) % len(good)])
        wrong.append(bad[hash_value('wrong:'+sketches[i]) % len(bad)])
    pairs.update(same_class=torch.tensor(same),wrong_class=torch.tensor(wrong))
    assert torch.equal(labels[selected],target[pairs['same_class']]) and (labels[selected]!=target[pairs['wrong_class']]).all()
    return torch.tensor(selected),pairs,skipped


def counterfactuals(base, bank, sketches, donor_features):
    u=source_geometry(sketches,base)
    coarse,score,basis,ctx,res=frame(u,base.atoms)
    candidates={}
    checks={'max_coarse_logit_error':0.,'max_norm_error':0.}
    for donor,image in donor_features.items():
        other=source_geometry(image,base)
        for name,(v,visible) in exchange(u,other,basis,ctx,res).items():
            coarse_score=(v[:,None]*base.atoms[coarse]).sum(2)
            err=float((v.norm(dim=1)-u.norm(dim=1)).abs().max())
            checks['max_norm_error']=max(checks['max_norm_error'],err)
            if name=='residual':
                err=float((coarse_score-score).abs().max())
                checks['max_coarse_logit_error']=max(checks['max_coarse_logit_error'],err)
                assert err<2e-10
                # Set to the archived original scores exactly after checking the algebra.
                coarse_score=score
                word,w=readout(v,visible,coarse,coarse_score,bank['fine'],'residual')
                candidates[donor+'_residual_gate']=synthesize(base,bank['target'],word,w)
            word,w=readout(v,visible,coarse,coarse_score,bank['fine'],'flat')
            candidates[donor+'_'+name]=synthesize(base,bank['target'],word,w)
    return candidates,checks


def mean_effects(aps):
    base=aps['self_flat']
    result={}
    for donor in ('paired','same_class','wrong_class'):
        if donor+'_both' not in aps:continue
        pv=aps[donor+'_visible'];pr=aps[donor+'_residual']; joint=aps[donor+'_both']
        result[donor]=dict(
            change_when_only_original_eight_coordinates_are_replaced=float((pv-base).mean()),
            change_when_only_orthogonal_component_is_replaced=float((pr-base).mean()),
            change_when_both_replaced=float((joint-base).mean()),
            interaction=float((joint-pv-pr+base).mean()),
            marginal_visible=float(((pv-base+joint-pr)/2).mean()),
            marginal_residual=float(((pr-base+joint-pv)/2).mean()),
            gate_residual_change=float((aps[donor+'_residual_gate']-aps['self_gate']).mean()))
    return result


def audit(split, base, bank, sketches, gallery, labels, target, coverage, variants):
    indices,donors,skipped=sample_donors(split,coverage,labels,target)
    samples=sketches[indices]
    blocks={}
    checks={}
    for start in range(0,len(samples),64):
        tr=slice(start,start+64)
        paired={k:gallery[v[tr]] for k,v in donors.items()}
        changed,stats=counterfactuals(base,bank,samples[tr],paired)
        for k,v in changed.items():blocks.setdefault(k,[]).append(v)
        for k,v in stats.items():checks[k]=max(checks.get(k,0.),v)
    query={k:torch.cat(xs) for k,xs in blocks.items()}
    query.update(self_flat=variants['flat'][indices],self_gate=variants['residual'][indices],baseline=variants['baseline'][indices])
    names=list(query)
    matrix=torch.stack([query[n] for n in names],dim=1)
    metric=per_query_metrics()
    ap,pr=[],[]
    masked=torch.stack(list(donors.values()),1)
    # Exact duplicate RGB embeddings carry identical score information for every text query.
    hashes=[hashlib.sha256(x.tobytes()).digest() for x in gallery.detach().cpu().numpy()]
    copies={}
    for j,key in enumerate(hashes):copies.setdefault(key,[]).append(j)
    exclusions=[]
    for i in range(len(indices)):
        omit=masked[i].unique()
        assert len(omit)==len(donors)
        omit=torch.tensor(sorted({j for index in omit.tolist() for j in copies[hashes[index]]}))
        exclusions.append(omit)
        keep=torch.ones(len(gallery),dtype=torch.bool)
        keep[omit]=False
        a,b,mk,pk=metric(matrix[i],gallery[keep.to(gallery.device)],labels[indices[i]].expand(len(names)),target[keep],split)
        ap.append(a.double());pr.append(b.double())
    a=torch.stack(ap);b=torch.stack(pr)
    aps={n:a[:,i] for i,n in enumerate(names)}
    prec={n:b[:,i] for i,n in enumerate(names)}
    report=dict(queries=len(indices), source_instances=len(indices) if 'paired' in donors else None,
        exact_pair_available='paired' in donors, skipped_unmatched_or_ambiguous=skipped,
        donor_count_per_query=len(donors), removed_gallery_rows_range=[min(map(len,exclusions)),max(map(len,exclusions))],
        eligible_for_method_table=False,labels_used=True,map_k=mk,p_k=pk,checks=checks,
        mAP={k:float(v.mean()) for k,v in aps.items()},precision={k:float(v.mean()) for k,v in prec.items()},
        factorial=mean_effects(aps))
    evidence=dict(indices=indices,donors=donors,excluded_gallery_rows=exclusions,labels=labels[indices],aps=aps,precisions=prec)
    return report,evidence

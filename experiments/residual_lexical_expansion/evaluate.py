"""Official retrieval with the same baseline geometry and residual-dependent fine names."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import os
import re
import sys
import time

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=Path('/kaggle/working/clip-rank')
sys.path[:0]=[str(ROOT/'noun-role-contrast-v1'),str(ROOT/'text-retrieval-utility-v1')]
import reference_query as reference
from diagnostics import per_query_metrics
from public_tasks import source_geometry
from bank import sha
from expansion import methods
from donors import audit

SPLITS=('sketchy_1','sketchy_2','tuberlin')
FULL=('baseline','residual','flat','matched_flat')
PILOT=('baseline','residual','flat','context','matched_flat','matched_context','matched_reversed')


def save_tensor(value,p):
    tmp=p.with_suffix('.partial')
    torch.save(value,tmp)
    os.replace(tmp,p)


def ci(delta,labels):
    y=labels.numpy()
    count=np.bincount(y)
    total=np.bincount(y,weights=delta.double().numpy())
    pick=np.random.default_rng(42).integers(0,len(count),size=(5000,len(count)))
    return np.quantile(total[pick].sum(1)/count[pick].sum(1),[.025,.975]).tolist()


def build_queries(base,bank,sketches):
    baselines=reference.query(base,sketches,k=8,beta=30.)
    ids,vectors={},{}
    weights=[]
    checks={}
    for start in range(0,len(sketches),80):
        part=slice(start,start+80)
        u=source_geometry(sketches[part],base)
        result,words,mass,errors=methods(base,bank,u)
        errors['baseline']=float((baselines[part]-result['baseline']).abs().max())
        assert errors['baseline']<1e-7
        result['baseline']=baselines[part]
        for n,v in result.items():vectors.setdefault(n,[]).append(v)
        for n,v in words.items():ids.setdefault(n,[]).append(v.cpu())
        for n,e in errors.items():checks[n]=max(checks.get(n,0.),e)
        weights.append(mass.cpu())
    return {k:torch.cat(x) for k,x in vectors.items()},{k:torch.cat(x) for k,x in ids.items()},torch.cat(weights),checks


def name_groups(split,labels,words,ids):
    classes=json.loads((ROOT/'sketchy/classes.json').read_text())[split]
    canonical=lambda w:re.sub('[^a-z0-9]','',w.lower())
    by_name={}
    for i,w in enumerate(words):by_name.setdefault(canonical(w),[]).append(i)
    cohort=torch.full_like(labels,2)
    hit={k:torch.zeros_like(labels,dtype=torch.bool) for k in ids}
    for c,cls in enumerate(classes):
        accepted=by_name.get(canonical(cls),[])
        if not accepted:continue
        mask=labels==c
        cohort[mask]=0 if min(accepted)<601 else 1
        for n,v in ids.items():
            hit[n][mask]=torch.isin(v[mask],torch.tensor(accepted)).any(1)
    return cohort,hit


def comparisons(aps,precisions,ids,cohort,hits,labels):
    result={}
    base=aps['baseline'].double()
    for n,ap in aps.items():
        v=ids[n];delta=ap.double()-base
        by_class={}
        for i,key in enumerate(('coarse_exact_available','fine_only','exact_absent')):
            mask=cohort==i
            by_class[key]=dict(queries=int(mask.sum()),delta=float(delta[mask].mean()) if mask.any() else None,
                exact_name_fraction=float(hits[n][mask].double().mean()) if i<2 and mask.any() else None)
        result[n]=dict(mAP=float(ap.mean()),precision=float(precisions[n].mean()),delta=float(delta.mean()),
            changed_support=int((v!=ids['baseline']).any(1).sum()),mean_fine_slots=float((v>=601).sum(1).double().mean()),
            cohorts=by_class)
    return result


@torch.inference_mode()
def run(split,base,bank,words,official):
    start=time.monotonic()
    sketch,photos,labels,target,coverage=reference.load_split(split)
    all_q,ids,weights,checks=build_queries(base,bank,sketch)
    selections=HERE/f'{split}-selections.pt'
    save_tensor(dict(ids=ids,weights=weights),selections)
    print('FIXED',split,len(sketch),sha(selections),flush=True)
    # Ground truth and matched-photo analyses begin after the inductive queries are frozen.
    prior_root=ROOT/'sketch-shape-binding-v1'
    previous=json.loads((prior_root/f'{split}.json').read_text())
    prior_file=prior_root/f'{split}-evidence.pt'
    assert coverage==previous['coverage'] and previous['protocol']==official and sha(prior_file)==previous['evidence_sha256']
    prior=torch.load(prior_file,weights_only=True,map_location='cpu')
    assert labels.equal(prior['labels']) and ids['baseline'].equal(prior['ids'])
    cohort,hits=name_groups(split,labels,words,ids)
    metrics=per_query_metrics()
    aps,prs={},{}
    for n in FULL:
        aps[n],prs[n],mk,pk=metrics(all_q[n],photos,labels,target,split)
        print('FULL',split,n,float(aps[n].mean()),flush=True)
    assert prior['aps']['baseline'].equal(aps['baseline']) and prior['precisions']['baseline'].equal(prs['baseline'])
    original_ap,original_p,am,pm=reference._retrieval_metrics(all_q['residual'],photos,labels,target,split)
    assert original_ap==aps['residual'].mean() and original_p==prs['residual'].mean() and (am,pm)==(mk,pk)
    checks['original_evaluator_full_primary']=True
    diff=aps['residual'].double()-aps['flat'].double()
    names_differ=(ids['residual']!=ids['flat']).any(1)
    same=~names_differ
    assert torch.equal(aps['residual'][same],aps['flat'][same])
    diff_matched=aps['residual'].double()-aps['matched_flat'].double()
    old=aps['baseline'].double()
    full_compare=comparisons(aps,prs,ids,cohort,hits,labels)
    # Select the same fixed controls as the last noun diagnostics.
    selection=torch.tensor(sorted(range(len(sketch)),key=lambda i:hashlib.sha256(f'noun-role-contrast-v1:{split}:{i}'.encode()).digest())[:1024])
    pilot_a={};pilot_p={}
    for n in PILOT:
        if n in aps:
            pilot_a[n],pilot_p[n]=aps[n][selection],prs[n][selection]
        else:
            pilot_a[n],pilot_p[n],_,_=metrics(all_q[n][selection],photos,labels[selection],target,split)
    pilot=comparisons(pilot_a,pilot_p,{n:v[selection] for n,v in ids.items()},cohort[selection],{n:v[selection] for n,v in hits.items()},labels[selection])
    privileged,pp=audit(split,base,bank,sketch,photos,labels,target,coverage,all_q)
    data=HERE/f'{split}-evidence.pt'
    save_tensor(dict(labels=labels,cohort=cohort,hits=hits,aps=aps,precisions=prs,
        pilot_indices=selection,pilot_AP=pilot_a,pilot_P=pilot_p,diagnostic=pp),data)
    result=dict(split=split,queries=len(sketch),gallery=len(photos),full_benchmark=True,map_k=mk,p_k=pk,
        primary='residual',protocol=official,coverage=coverage,reference='beta30-text-baseline-v1',
        backbone='original frozen OpenAI CLIP ViT-B/32',training=False,gradients=False,augmentation=False,
        inference='one_sketch_to_single_text_embedding_cosine_original_RGB',previously_inspected_splits=True,
        dictionary_sha256=json.loads((HERE/'dictionary.json').read_text())['sha256'],source_sha256=sha(selections),
        evidence_sha256=sha(data),checks=checks,full=full_compare,pilot_1024=pilot,
        matched=dict(queries_different_from_flat=int(names_differ.sum()),
            delta_vs_flat=float(diff.mean()),delta_vs_flat_when_different=float(diff[names_differ].mean()) if names_differ.any() else None,
            delta_vs_spectrum_matched_flat=float(diff_matched.mean()),vs_baseline_class_bootstrap=ci(aps['residual'].double()-old,labels),
            vs_flat_class_bootstrap=ci(diff,labels),
            baseline_or_gated_oracle_gain=float((torch.maximum(old,aps['residual'].double())-old).mean())),
        donor_diagnosis=privileged,seconds=time.monotonic()-start)
    tmp=HERE/f'{split}.partial'
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    tmp.replace(HERE/f'{split}.json')
    print('COMPLETE',split,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('splits',nargs='+',choices=SPLITS)
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    official=reference.protocol()
    cfg=json.loads((reference.B/'config.json').read_text())
    assert all(sha(reference.B/n)==h for n,h in cfg['assets'].items())
    base=SimpleNamespace(**{k:v.double() for k,v in torch.load(reference.B/'constants.pt',map_location='cuda',weights_only=True).items() if not k.startswith('rotation_')})
    manifest=json.loads((HERE/'dictionary.json').read_text())
    assert sha(HERE/'dictionary.pt')==manifest['sha256'] and manifest['checkpoint']==cfg['clip_parameter_sha256']
    words=json.loads((ROOT/'text-retrieval-utility-v1/inputs/words20k.json').read_text())
    bank=torch.load(HERE/'dictionary.pt',map_location='cuda',weights_only=True)
    for split in args.splits:
        assert not (HERE/f'{split}.json').exists(),split
        run(split,base,bank,words,official)


if __name__=='__main__':
    main()

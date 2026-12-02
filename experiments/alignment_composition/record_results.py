"""Persist diagnostic results and exact provenance without promoting a method."""
from pathlib import Path
import json,time
import torch


def record(c,qc,gc,classes,folds,geometry,gbase,gp):
    reference={x['condition']:x['mAP'] for x in c['reference']['results']}
    mapping={'native_posterior':'native_posterior','tangent_cosine':'text_tangent_inductive','population_cosine':'separate_rotations_transductive'}
    errors={new:abs(float(c['aps'][new].mean())-reference[old]) for new,old in mapping.items()}
    assert max(errors.values())<1e-6,errors
    norm_summary={}
    for key,x in [('tangent',gbase),('population',gp)]:
        values=x.norm(dim=-1)
        norm_summary[key]=dict(min=float(values.min()),max=float(values.max()),mean=float(values.mean()),std=float(values.std()),quantiles=torch.quantile(values,torch.tensor([.1,.25,.5,.75,.9],device=x.device,dtype=x.dtype)).tolist())
    comparisons={}
    for a,b in [('population_cosine','tangent_cosine'),('balanced_class_cosine','population_cosine'),('disjoint_class_cosine','balanced_class_cosine'),('mismatched_class_cosine','disjoint_class_cosine'),('tangent_no_gallery_norm','tangent_cosine'),('population_no_gallery_norm','population_cosine')]:
        delta=c['aps'][a]-c['aps'][b]
        comparisons[a+' minus '+b]=dict(delta_mAP=float(delta.mean()),paired_se=float(delta.std()/len(delta)**.5))
    result=dict(split=c['split'],full_benchmark=False,sampled_queries=1024,gallery_count=len(c['g']),rank=50,vocabulary=601,diagnostic_only=True,
        evaluation=c['audit'],coverage=c['coverage'],reference_errors=errors,geometry=geometry,folds=folds,
        norm_summary=norm_summary,comparisons=comparisons,results=c['records'],elapsed_seconds=time.time()-c['start'],
        inference_eligibility='Class means, class routing and population means are diagnostics only; no candidate promoted.')
    O=Path('/kaggle/working/clip-rank/alignment-composition-v1');split=c['split']
    (O/(split+'.json')).write_text(json.dumps(result,indent=2))
    torch.save(dict(indices=c['sel'],ap=c['aps'],precision=c['precisions'],classes=classes,query_centroids=qc.cpu(),gallery_centroids=gc.cpu(),columns=c['columns'].cpu(),text_mean=c['mu'].cpu()),O/(split+'-evidence.pt'))
    print('COMPLETE',split,json.dumps(geometry),flush=True)

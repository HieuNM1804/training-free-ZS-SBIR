from pathlib import Path
import json,hashlib,zipfile
import torch
P=Path('/kaggle/working/clip-rank');O=P/'independent-photo-memory'
assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
checks={}
for split in ('sketchy_1','sketchy_2','tuberlin'):
    d=json.loads((O/('full-'+split+'.json')).read_text());x=torch.load(O/('full-'+split+'.pt'),weights_only=True)
    prior=torch.load(P/'two-mechanism-feasibility'/('full-'+split+'.pt'),weights_only=True);sel=x['selected']
    assert torch.equal(x['query_labels'],prior['query_labels'][sel]) and torch.equal(x['gallery_labels'],prior['gallery_labels'])
    error=float((x['clip64_ap']-prior['native_donor64_ap'][sel]).abs().max());assert error<2e-6,error
    pilot=json.loads((O/(split+'.json')).read_text());assert pilot['parameter_hash_before']==pilot['parameter_hash_after']
    comparisons={};classes=x['query_labels'].unique()
    for name,reference in [('dino_vs_baseline','baseline'),('dino_vs_clip64','clip64')]:
        delta=(x['dino64_ap']-x[reference+'_ap'])*100
        macro=torch.stack([delta[x['query_labels']==c].mean() for c in classes])
        idx=torch.randint(len(macro),(10000,len(macro)),generator=torch.Generator().manual_seed(137))
        comparisons[name]=dict(query_delta=float(delta.mean()),class_macro=float(macro.mean()),class_bootstrap_95=macro[idx].mean(1).quantile(torch.tensor([.025,.975])).tolist(),per_class=macro.tolist())
    for name in ('baseline','clip64','dino64'):
        ap=x[name+'_ap'];assert len(ap)==len(prior['query_labels']) and torch.isfinite(ap).all()
        assert abs(float(ap.mean()*100)-d['reports'][name]['mAP'])<2e-5
    checks[split]=dict(clip64_full_replay_error=error,parameter_hash=pilot['parameter_hash_after'],checks=d['checks'],comparisons=comparisons,
        feature_sha256=hashlib.sha256((O/(split+'-features.pt')).read_bytes()).hexdigest(),neighbor_sha256=hashlib.sha256((O/(split+'-neighbors.pt')).read_bytes()).hexdigest())
    print(split,{k:round(v['mAP'],6) for k,v in d['reports'].items()},flush=True)
(O/'full-verification.json').write_text(json.dumps(checks,indent=2))
with zipfile.ZipFile(O/'full-evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(O.iterdir()):
        if f.is_file() and f.suffix in ('.json','.py','.pt','.log') and not f.name.endswith(('-features.pt','-neighbors.pt')):z.write(f,f.name)
    z.write(P/'independent-encoder-diagnosis/inference.py','feature-inference.py')
    z.write(P/'two-mechanism-feasibility/banks.py','neighbor-source.py')
raw=(O/'full-evidence.zip').read_bytes();meta=dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())
(O/'full-export-meta.json').write_text(json.dumps(meta));print('EXPORT',json.dumps(meta))
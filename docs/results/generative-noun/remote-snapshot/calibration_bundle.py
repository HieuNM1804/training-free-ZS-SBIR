from pathlib import Path
import json,hashlib,zipfile
import torch
P=Path('/kaggle/working/clip-rank/generative-noun-likelihood')
assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
blank=torch.load(P/'blank-scores.pt',weights_only=True)
record=json.loads((P/'blank-scores.json').read_text())
assert record['parameter_hash_before']==record['parameter_hash_after']
checks={}
for split in ('sketchy_1','sketchy_2','tuberlin'):
    d=json.loads((P/('calibration-'+split+'.json')).read_text())
    x=torch.load(P/('calibration-'+split+'.pt'),weights_only=True)
    raw=torch.load(P/(split+'-scores.pt'),weights_only=True)
    previous=torch.load(P/(split+'.pt'),weights_only=True)
    assert raw['sequences']==blank['sequences']
    recomputed=(raw['log_scores']-blank['log_scores']).softmax(-1)
    error=float((recomputed-x['calibrated_posterior']).abs().max());assert error<2e-6
    assert torch.equal(x['selected'],previous['selected'])
    comparison={};labels=x['query_labels'];classes=labels.unique()
    for name in ('calibrated','calibrated_visual'):
        ap=x[name+'_ap'];assert torch.isfinite(ap).all() and len(ap)==128
        assert abs(float(ap.mean()*100)-d['reports'][name]['mAP'])<2e-5
        delta=100*(ap-x['baseline_ap'])
        macro=torch.stack([delta[labels==c].mean() for c in classes])
        idx=torch.randint(len(macro),(10000,len(macro)),generator=torch.Generator().manual_seed(137))
        comparison[name]=dict(query_delta=float(delta.mean()),class_macro=float(macro.mean()),class_bootstrap_95=macro[idx].mean(1).quantile(torch.tensor([.025,.975])).tolist())
    checks[split]=dict(posterior_replay_error=error,checks=d['checks'],comparisons=comparison)
    print(split,{k:v['mAP'] for k,v in d['reports'].items()})
(P/'calibration-verification.json').write_text(json.dumps(checks,indent=2))
with zipfile.ZipFile(P/'calibration-evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(P.iterdir()):
        if f.is_file() and f.suffix in ('.json','.py','.pt','.log'):z.write(f,f.name)
raw=(P/'calibration-evidence.zip').read_bytes()
meta=dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())
(P/'calibration-export-meta.json').write_text(json.dumps(meta));print('EXPORT',json.dumps(meta))

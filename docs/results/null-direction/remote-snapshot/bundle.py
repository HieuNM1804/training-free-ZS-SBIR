from pathlib import Path
import json,hashlib,zipfile
import torch
P=Path('/kaggle/working/clip-rank/null-direction-intervention')
assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
checks={}
for split in ['sketchy_1','sketchy_2','tuberlin']:
    d=json.loads((P/(split+'.json')).read_text());x=torch.load(P/(split+'.pt'),weights_only=True)
    f=json.loads((P/(split+'-features.json')).read_text())
    assert f['parameter_hash_before']==f['parameter_hash_after']
    old=torch.load(P.parent/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True)
    assert torch.equal(x['selected'],old['selected'])
    assert torch.equal(x['query_labels'],old['query_labels']) and torch.equal(x['gallery_labels'],old['gallery_labels'])
    assert torch.equal(x['cached_ap'],old['baseline_ap'])
    labels=x['query_labels'];classes=labels.unique();comparisons={}
    for name,delta in dict(remove_vs_native=x['remove_ap']-x['native_ap'],matched_vs_native=x['matched_ap']-x['native_ap'],remove_vs_matched=x['remove_ap']-x['matched_ap']).items():
        delta=100*delta;macro=torch.stack([delta[labels==c].mean() for c in classes])
        ix=torch.randint(len(macro),(10000,len(macro)),generator=torch.Generator().manual_seed(137))
        comparisons[name]=dict(query_delta=float(delta.mean()),class_macro=float(macro.mean()),class_bootstrap_95=macro[ix].mean(1).quantile(torch.tensor([.025,.975])).tolist(),per_class=macro.tolist())
    for name in d['reports']:
        ap=x[name+'_ap'];assert len(ap)==768 and torch.isfinite(ap).all()
        assert abs(float(ap.mean()*100)-d['reports'][name]['mAP'])<2e-5
    checks[split]=dict(identity_replay=True,parameters_unchanged=True,comparisons=comparisons,checks=d['checks'],fixture=f['checks'],feature_sha256=hashlib.sha256((P/(split+'-features.pt')).read_bytes()).hexdigest())
(P/'verification.json').write_text(json.dumps(checks,indent=2))
with zipfile.ZipFile(P/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(P.iterdir()):
        if f.is_file() and f.suffix in ['.json','.py','.log','.pt'] and not f.name.endswith('-features.pt'):z.write(f,f.name)
raw=(P/'evidence.zip').read_bytes();meta=dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())
(P/'export-meta.json').write_text(json.dumps(meta));print('EXPORT',json.dumps(meta))

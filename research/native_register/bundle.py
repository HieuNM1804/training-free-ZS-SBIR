from pathlib import Path
import json,hashlib,zipfile
import torch
P=Path('/kaggle/working/clip-rank/native-register-recycling')
assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
checks={}
for split in ['sketchy_1','sketchy_2','tuberlin']:
    d=json.loads((P/(split+'.json')).read_text());x=torch.load(P/(split+'.pt'),weights_only=True)
    f=json.loads((P/(split+'-features.json')).read_text())
    assert f['parameter_hash_before']==f['parameter_hash_after']
    old=torch.load(P.parent/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True)
    assert torch.equal(x['selected'],old['selected'][:256])
    assert torch.equal(x['query_labels'],old['query_labels'][:256]) and torch.equal(x['gallery_labels'],old['gallery_labels'])
    assert torch.equal(x['cached_ap'],old['baseline_ap'][:256])
    labels=x['query_labels'];classes=labels.unique();comparisons={}
    differences={n+'_vs_native':x[n+'_ap']-x['native_ap'] for n in ['delete','recycle','shifted_receiver','shifted_neurons']}
    differences.update({'recycle_vs_'+n:x['recycle_ap']-x[n+'_ap'] for n in ['delete','shifted_receiver','shifted_neurons']})
    for name,delta in differences.items():
        delta=100*delta;macro=torch.stack([delta[labels==c].mean() for c in classes])
        ix=torch.randint(len(macro),(10000,len(macro)),generator=torch.Generator().manual_seed(137))
        comparisons[name]=dict(query_delta=float(delta.mean()),class_macro=float(macro.mean()),class_bootstrap_95=macro[ix].mean(1).quantile(torch.tensor([.025,.975])).tolist(),per_class=macro.tolist())
    for name in d['reports']:
        ap=x[name+'_ap'];assert len(ap)==256 and torch.isfinite(ap).all()
        assert abs(float(ap.mean()*100)-d['reports'][name]['mAP'])<2e-5
    raw=torch.load(P/(split+'-features.pt'),weights_only=True)
    calibration=raw['calibration']
    assert torch.equal(calibration['scores'].mean(0),calibration['mean_scores'])
    compact_calibration={k:v for k,v in calibration.items() if k!='scores'}
    torch.save(dict(statistics=raw['statistics'],calibration=compact_calibration,receivers=raw['receivers']),P/(split+'-diagnostics.pt'))
    medians={k:v.flatten(0,1).median(0).values.tolist() for k,v in raw['statistics'].items()}
    checks[split]=dict(identity_replay=True,parameters_unchanged=True,comparisons=comparisons,checks=d['checks'],fixture=f['checks'],calibration=f['calibration'],statistic_medians=medians,feature_sha256=hashlib.sha256((P/(split+'-features.pt')).read_bytes()).hexdigest())
    print(split,{k:v['mAP'] for k,v in d['reports'].items()},flush=True)
checks['sources']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in P.glob('*.py')}
(P/'verification.json').write_text(json.dumps(checks,indent=2))
with zipfile.ZipFile(P/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(P.iterdir()):
        if f.is_file() and f.suffix in ['.json','.py','.log','.pt'] and not f.name.endswith('-features.pt'):z.write(f,f.name)
raw=(P/'evidence.zip').read_bytes();meta=dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())
(P/'export-meta.json').write_text(json.dumps(meta));print('EXPORT',json.dumps(meta))

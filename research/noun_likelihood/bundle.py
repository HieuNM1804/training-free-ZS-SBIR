from pathlib import Path
import json,hashlib,zipfile
import torch
P=Path('/kaggle/working/clip-rank');O=P/'generative-noun-likelihood'
assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
checks={}
for split in ('sketchy_1','sketchy_2','tuberlin'):
    d=json.loads((O/(split+'.json')).read_text());x=torch.load(O/(split+'.pt'),weights_only=True)
    raw=torch.load(O/(split+'-scores.pt'),weights_only=True)
    record=json.loads((O/(split+'-scores.json')).read_text())
    old=torch.load(P/'generative-semantic-diagnosis'/(split+'.pt'),weights_only=True)
    assert torch.equal(old['selected'],x['selected'])
    assert record['parameter_hash_before']==record['parameter_hash_after']
    assert raw['log_scores'].shape==(128,601) and torch.isfinite(raw['log_scores']).all()
    assert torch.allclose(raw['log_scores'].softmax(-1),x['posterior'],atol=2e-6,rtol=0)
    assert all(s[0]==0 and s[-1]==2 for s in raw['sequences'])
    comparisons={};labels=x['query_labels'];classes=labels.unique()
    for name in d['reports']:
        ap=x[name+'_ap'];assert len(ap)==128 and torch.isfinite(ap).all()
        assert ((ap>=0)&(ap<=1+1e-6)).all()
        assert abs(float(ap.mean()*100)-d['reports'][name]['mAP'])<2e-5
        delta=100*(ap-x['baseline_ap'])
        macro=torch.stack([delta[labels==c].mean() for c in classes])
        idx=torch.randint(len(macro),(10000,len(macro)),generator=torch.Generator().manual_seed(137))
        comparisons[name]=dict(query_delta=float(delta.mean()),class_macro=float(macro.mean()),class_bootstrap_95=macro[idx].mean(1).quantile(torch.tensor([.025,.975])).tolist())
    checks[split]=dict(checks=d['checks'],fixture=record['fixture'],prefix_cancellation=record['prefix_cancellation_max_error'],parameter_hash=record['parameter_hash_after'],comparisons=comparisons)
    print(split,{k:v['mAP'] for k,v in d['reports'].items()})
(O/'verification.json').write_text(json.dumps(checks,indent=2))
with zipfile.ZipFile(O/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(O.iterdir()):
        if f.is_file() and f.suffix in ('.json','.py','.pt','.log'):z.write(f,f.name)
raw=(O/'evidence.zip').read_bytes();meta=dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())
(O/'export-meta.json').write_text(json.dumps(meta));print('EXPORT',json.dumps(meta))

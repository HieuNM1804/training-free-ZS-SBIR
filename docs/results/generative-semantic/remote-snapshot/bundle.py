from pathlib import Path
import json,hashlib,zipfile
import torch
P=Path('/kaggle/working/clip-rank/generative-semantic-diagnosis')
assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
checks={}
for split in ('sketchy_1','sketchy_2','tuberlin'):
    d=json.loads((P/(split+'.json')).read_text())
    c=json.loads((P/(split+'-captions.json')).read_text())
    x=torch.load(P/(split+'.pt'),weights_only=True)
    old=torch.load(P.parent/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True)
    assert torch.equal(x['selected'],old['selected'][:128])
    assert torch.equal(x['query_labels'],old['query_labels'][:128])
    assert torch.equal(x['gallery_labels'],old['gallery_labels'])
    assert c['parameter_hash_before']==c['parameter_hash_after']
    assert all(c['repeat_equal']) and len(c['captions'])==128
    assert d['text_checks']['parameter_hash_before']==d['text_checks']['parameter_hash_after']
    classes=x['query_labels'].unique();comparisons={}
    for name in d['reports']:
        ap=x[name+'_ap'];assert len(ap)==128 and torch.isfinite(ap).all()
        assert ((ap>=0)&(ap<=1+1e-6)).all()
        assert abs(float(ap.mean()*100)-d['reports'][name]['mAP'])<2e-5
        delta=100*(ap-x['baseline_ap'])
        macro=torch.stack([delta[x['query_labels']==k].mean() for k in classes])
        idx=torch.randint(len(macro),(10000,len(macro)),generator=torch.Generator().manual_seed(137))
        comparisons[name]=dict(query_delta=float(delta.mean()),class_macro=float(macro.mean()),class_bootstrap_95=macro[idx].mean(1).quantile(torch.tensor([.025,.975])).tolist())
    checks[split]=dict(identity_replay=True,caption_batch_replay=True,parameters_unchanged=True,comparisons=comparisons,checks=d['checks'])
(P/'verification.json').write_text(json.dumps(checks,indent=2))
manifest={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in P.glob('*.py')}
(P/'final-source-manifest.json').write_text(json.dumps(manifest,indent=2))
with zipfile.ZipFile(P/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(P.iterdir()):
        if f.is_file() and f.suffix in ('.json','.py','.pt','.log'):z.write(f,f.name)
raw=(P/'evidence.zip').read_bytes()
meta=dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())
(P/'export-meta.json').write_text(json.dumps(meta));print('EXPORT',json.dumps(meta))

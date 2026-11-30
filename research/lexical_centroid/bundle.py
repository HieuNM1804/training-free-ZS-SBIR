from pathlib import Path
import json,hashlib,zipfile
import torch
P=Path('/kaggle/working/clip-rank/lexical-centroid-control')
assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
checks={}
for kind in ['name','gloss']:
    e=json.loads((P/(kind+'-encode.json')).read_text())
    assert e['parameter_hash_before']==e['parameter_hash_after']
    checks[kind]=e
for split in ['sketchy_1','sketchy_2','tuberlin']:
    d=json.loads((P/(split+'.json')).read_text());x=torch.load(P/(split+'.pt'),weights_only=True)
    old=torch.load(P.parent/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True)
    assert torch.equal(x['selected'],old['selected'][:256])
    assert torch.equal(x['query_labels'],old['query_labels'][:256])
    assert torch.equal(x['gallery_labels'],old['gallery_labels'])
    assert torch.equal(x['native_ap'],old['baseline_ap'][:256])
    expected=json.loads((P.parent/'public-vocabulary-control'/(split+'.json')).read_text())['selected_paths'][:256]
    assert d['selected_paths']==expected
    for name in d['reports']:
        ap=x[name+'_ap'];assert len(ap)==256 and torch.isfinite(ap).all()
        assert abs(float(ap.mean()*100)-d['reports'][name]['mAP'])<2e-5
    checks[split]=dict(identity_replay=True,checks=d['checks'],reports=d['reports'])
    print(split,{k:round(v['mAP'],6) for k,v in d['reports'].items()})
checks['large_artifacts']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in P.glob('*.pt') if f.name.endswith(('-bank.pt','-centroids.pt'))}
checks['source_manifest']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in P.glob('*.py')}
(P/'verification.json').write_text(json.dumps(checks,indent=2))
with zipfile.ZipFile(P/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(P.iterdir()):
        if f.is_file() and f.suffix in ['.json','.py','.log','.pt'] and not f.name.endswith(('-bank.pt','-centroids.pt')):z.write(f,f.name)
raw=(P/'evidence.zip').read_bytes();meta=dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())
(P/'export-meta.json').write_text(json.dumps(meta));print('EXPORT',json.dumps(meta))

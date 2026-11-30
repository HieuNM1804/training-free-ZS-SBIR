from pathlib import Path
import json,hashlib,zipfile
import torch
P=Path('/kaggle/working/clip-rank');O=P/'dictionary-partition-factorial'
assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
checks={}
for split in ('sketchy_1','sketchy_2','tuberlin'):
    d=json.loads((O/(split+'.json')).read_text());x=torch.load(O/(split+'.pt'),weights_only=True)
    f=P/'coupled-tree-inference-control'/(split+'.pt');old=torch.load(f,weights_only=True)
    assert d['partition_sha256']==hashlib.sha256(f.read_bytes()).hexdigest()
    assert torch.equal(x['selected'],old['selected'])
    for name in ('baseline','native_grouped','public','public_grouped'):
        ap=x[name+'_ap'];pr=x[name+'_precision']
        assert len(ap)==768 and len(pr)==768 and torch.isfinite(ap).all()
        assert ((ap>=0)&(ap<=1+1e-6)).all()
        assert abs(float(ap.mean()*100)-d['reports'][name]['mAP'])<2e-5
    checks[split]=dict(hashes_and_query_order=True,checks=d['checks'],comparisons=d['comparisons'])
(O/'verification.json').write_text(json.dumps(checks,indent=2))
with zipfile.ZipFile(O/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(O.iterdir()):
        if f.is_file() and f.suffix in ('.json','.py','.pt','.log'):z.write(f,f.name)
raw=(O/'evidence.zip').read_bytes();meta=dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())
(O/'export-meta.json').write_text(json.dumps(meta));print('EXPORT',json.dumps(meta))
for s,c in checks.items():print(s,json.dumps(c['comparisons']))
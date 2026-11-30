from pathlib import Path
import json,hashlib,zipfile
import numpy as np
import torch
from merge import fixture
P=Path('/kaggle/working/clip-rank/shared-concept-agglomeration')
assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)

def equivalent(a,b):
    pairs=torch.unique(torch.stack([a,b],1),dim=0)
    return len(pairs)==len(torch.unique(a))==len(torch.unique(b))

checks=dict(fixture=fixture())
for split in ['sketchy_1','sketchy_2','tuberlin']:
    d=json.loads((P/(split+'.json')).read_text());x=torch.load(P/(split+'.pt'),weights_only=True)
    old=torch.load(P.parent/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True)
    assert torch.equal(x['selected'],old['selected'])
    assert torch.equal(x['query_labels'],old['query_labels']) and torch.equal(x['gallery_labels'],old['gallery_labels'])
    assert torch.equal(x['baseline_ap'],old['baseline_ap'])
    assert torch.equal(x['independent_tree_semantic_ap'],old['independent_ap'])
    expected=json.loads((P.parent/'public-vocabulary-control'/(split+'.json')).read_text())['selected_paths']
    assert d['selected_paths']==expected
    equivalences={}
    for name in ['joint','word_shuffle']:
        equivalences[name]=[equivalent(a,b) for a,b in zip(x['partitions']['independent_free'],x['partitions'][name])]
    for name in d['reports']:
        ap=x[name+'_ap'];assert len(ap)==768 and torch.isfinite(ap).all()
        assert abs(float(ap.mean()*100)-d['reports'][name]['mAP'])<2e-5
    delta=x['joint_semantic_ap']-x['independent_free_semantic_ap']
    checks[split]=dict(partition_equivalence=equivalences,joint_independent_ap_max_error=float(delta.abs().max()),joint_independent_delta_mAP=float(delta.mean()*100),checks=d['checks'],reports=d['reports'])
    print(split,'equivalent',equivalences,'delta',float(delta.mean()*100))
    print({k:round(v['mAP'],6) for k,v in d['reports'].items()})
checks['source_hashes']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in P.glob('*.py')}
(P/'verification.json').write_text(json.dumps(checks,indent=2))
with zipfile.ZipFile(P/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(P.iterdir()):
        if f.is_file() and f.suffix in ['.json','.py','.log','.pt']:z.write(f,f.name)
raw=(P/'evidence.zip').read_bytes();meta=dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())
(P/'export-meta.json').write_text(json.dumps(meta));print('EXPORT',json.dumps(meta))

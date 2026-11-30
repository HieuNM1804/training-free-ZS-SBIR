from pathlib import Path
import json,hashlib,zipfile
import torch
from analysis import contrasts
P=Path('/kaggle/working/clip-rank');O=P/'generative-domain-factorial'
assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
checks={}
for split in ('sketchy_1','sketchy_2','tuberlin'):
    d=json.loads((O/(split+'.json')).read_text());x=torch.load(O/(split+'.pt'),weights_only=True)
    previous=torch.load(P/'generative-noun-likelihood'/(split+'.pt'),weights_only=True)
    assert torch.equal(x['selected'],previous['selected'])
    assert torch.equal(x['query_labels'],previous['query_labels'])
    assert len(x['gallery_selected'])==256 and len(x['gallery_selected'].unique())==256
    assert d['contrasts']==contrasts(x)
    hashes={};fixtures={}
    for shard in range(2):
        stem=split+'-'+str(shard)+'-scores'
        record=json.loads((O/(stem+'.json')).read_text())
        assert record['parameter_hash_before']==record['parameter_hash_after']
        assert record['selected']==x['gallery_selected'][shard*128:(shard+1)*128].tolist()
        raw=torch.load(O/(stem+'.pt'),weights_only=True)
        assert raw['log_scores'].shape==(128,601) and torch.isfinite(raw['log_scores']).all()
        hashes[str(shard)]=hashlib.sha256((O/(stem+'.pt')).read_bytes()).hexdigest()
        fixtures[str(shard)]=record['fixture']
    for name in d['reports']:
        ap=x[name+'_ap'];assert len(ap)==128 and torch.isfinite(ap).all()
        assert ((ap>=0)&(ap<=1+1e-6)).all()
        assert abs(float(ap.mean()*100)-d['reports'][name]['mAP'])<2e-5
    checks[split]=dict(identities=True,contrast_replay=True,parameters_unchanged=True,raw_score_hashes=hashes,fixtures=fixtures,metric_checks=d['checks'])
    print(split,{k:v['mAP'] for k,v in d['reports'].items()},'missing',d['queries_without_positive'])
(O/'verification.json').write_text(json.dumps(checks,indent=2))
with zipfile.ZipFile(O/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(O.iterdir()):
        if f.is_file() and f.suffix in ('.json','.py','.pt','.log'):z.write(f,f.name)
raw=(O/'evidence.zip').read_bytes();meta=dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())
(O/'export-meta.json').write_text(json.dumps(meta));print('EXPORT',json.dumps(meta))

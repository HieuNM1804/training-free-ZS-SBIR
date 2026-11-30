from pathlib import Path
import json,hashlib,zipfile
import torch
from neighborhood import stats
P=Path('/kaggle/working/clip-rank');O=P/'encoder-neighborhood-audit'
assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
checks={}
for split in ('sketchy_1','sketchy_2','tuberlin'):
    d=json.loads((O/(split+'.json')).read_text());x=torch.load(O/(split+'.pt'),weights_only=True)
    original=torch.load(P/'independent-encoder-diagnosis'/(split+'.pt'),weights_only=True)
    assert torch.equal(x['selected'],original['selected']) and torch.equal(x['gallery_selected'],original['gallery_selected'])
    for direction,rows in x['values'].items():
        labels=x['query_labels'] if direction.startswith('sketch') else x['gallery_labels']
        for name,values in rows.items():
            for key,v in values.items():
                assert torch.isfinite(v).all() and ((v>=0)&(v<=1)).all()
                assert stats(v,labels)==d['reports'][direction]['representations'][name][key]
    checks[split]=dict(identity_replay=True,statistics_replay=True,finite_bounds=True)
(O/'verification.json').write_text(json.dumps(checks,indent=2))
with zipfile.ZipFile(O/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(O.iterdir()):
        if f.is_file() and f.suffix in ('.json','.py','.pt','.log'):z.write(f,f.name)
raw=(O/'evidence.zip').read_bytes();meta=dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())
(O/'export-meta.json').write_text(json.dumps(meta));print('EXPORT',json.dumps(meta))
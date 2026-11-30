from pathlib import Path
import json,hashlib,zipfile
import numpy as np
import torch
from analysis import summarize,auc
P=Path('/kaggle/working/clip-rank');O=P/'taxonomic-naming-diagnosis'
assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
checks={}
for split in ('sketchy_1','sketchy_2','tuberlin'):
    d=json.loads((O/(split+'.json')).read_text());x=torch.load(O/(split+'.pt'),weights_only=True)
    q=x['qkeep'];g=x['gkeep'];scores={k:v.numpy() for k,v in x['scores'].items()}
    replay=summarize(scores,x['ql'][q].numpy(),x['gl'][g].numpy(),x['qp'][q].numpy(),x['gp'][g].numpy())
    assert replay==d['stats']
    assert all(s.shape==(len(q),len(g)) and np.isfinite(s).all() for s in scores.values())
    checks[split]=dict(replay_exact=True,shape_and_finiteness=True)
assert auc([True,False],[1,1])==.5 and auc([True,False],[1,0])==1
wn=Path('/usr/share/nltk_data/corpora/wordnet.zip')
checks['wordnet_sha256']=hashlib.sha256(wn.read_bytes()).hexdigest()
assert checks['wordnet_sha256']=='cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59'
checks['ties_fixture']=True
(O/'verification.json').write_text(json.dumps(checks,indent=2))
with zipfile.ZipFile(O/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(O.iterdir()):
        if f.is_file() and f.suffix in ('.json','.py','.pt','.log'):z.write(f,f.name)
raw=(O/'evidence.zip').read_bytes();meta=dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())
(O/'export-meta.json').write_text(json.dumps(meta));print('EXPORT',json.dumps(meta))
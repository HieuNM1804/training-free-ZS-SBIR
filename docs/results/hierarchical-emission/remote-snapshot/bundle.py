from pathlib import Path
import sys,json,hashlib,zipfile
import numpy as np
import torch
P=Path('/kaggle/working/clip-rank');O=P/'hierarchical-emission-diagnosis'
sys.path.append(str(P/'shared-support-diagnosis'))
from metrics import assess
from evidence import fixture
assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
inputs=json.loads((P/'prompt-emission-factorial/results.json').read_text())
verification=dict(evidence_fixture=fixture(),splits={})
for split in ['sketchy_1','sketchy_2','tuberlin']:
    x=torch.load(O/(split+'.pt'),weights_only=True);d=json.loads((O/(split+'.json')).read_text())
    rng=np.random.default_rng(137)
    for i,row in enumerate(inputs[split]['rows']):
        for name,key in [('query_counts','query_drawing'),('photo_counts','photo_photo')]:
            original=np.array(row['counts'][key][0],dtype=np.int64)
            replay=rng.multivariate_hypergeometric(original,min(32,int(original.sum())))
            assert np.array_equal(replay,x[name][i].numpy())
    for name,m in x['matrices'].items():
        report,assignment=assess(m.numpy());assert report==d['reports'][name]
        assert np.array_equal(assignment,x['assignments'][name].numpy())
    verification['splits'][split]=dict(count_replay_exact=True,metrics_replay_exact=True,reports=d['reports'],checks=d['checks'],seconds=d['seconds'])
verification['sources']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in O.glob('*.py')}
verification['metrics_dependency_sha256']=hashlib.sha256((P/'shared-support-diagnosis/metrics.py').read_bytes()).hexdigest()
verification['input_sha256']=hashlib.sha256((P/'prompt-emission-factorial/results.json').read_bytes()).hexdigest()
(O/'verification.json').write_text(json.dumps(verification,indent=2))
with zipfile.ZipFile(O/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(O.iterdir()):
        if f.suffix in ['.json','.py','.log','.pt']:z.write(f,f.name)
    z.write(P/'shared-support-diagnosis/metrics.py','metrics_dependency.py')
raw=(O/'evidence.zip').read_bytes();print('EXPORT',json.dumps(dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())))

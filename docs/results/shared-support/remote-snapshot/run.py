from pathlib import Path
import json,hashlib,zipfile
import numpy as np
import torch
from evidence import integrated,common,fixture
from metrics import assess,assignment_fixture
P=Path('/kaggle/working/clip-rank');O=P/'shared-support-diagnosis'
assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
d=json.loads((P/'prompt-emission-factorial/results.json').read_text())
reports=dict(evidence_fixture=fixture(),assignment_fixture=assignment_fixture(),splits={})
for split,source in d.items():
    a=np.array([row['counts']['query_drawing'][0] for row in source['rows']]);b=np.array([row['counts']['photo_photo'][0] for row in source['rows']]);n=len(a)
    assert a.shape==b.shape==(len(source['classes']),601)
    assert np.array_equal(a.sum(1),b.sum(1))
    la=[integrated(c) for c in a];lb=[integrated(c) for c in b]
    shared=np.array([[integrated(x,y)-la[i]-lb[j] for j,y in enumerate(b)] for i,x in enumerate(a)])
    equal=np.array([[common(x+y)-common(x)-common(y) for y in b] for x in a])
    aq=a>0;bg=b>0;intersection=aq.astype(int)@bg.astype(int).T
    union=aq.sum(1)[:,None]+bg.sum(1)[None,:]-intersection
    jaccard=intersection/union;cosine=(a/np.linalg.norm(a,axis=1,keepdims=True))@(b/np.linalg.norm(b,axis=1,keepdims=True)).T
    matrices=dict(shared_support=shared,common_frequency=equal,jaccard=jaccard,count_cosine=cosine)
    rows={};assignments={}
    for name,matrix in matrices.items():
        assert np.isfinite(matrix).all();rows[name],assignments[name]=assess(matrix)
    torch.save(dict(matrices={k:torch.from_numpy(v) for k,v in matrices.items()},assignments={k:torch.from_numpy(v) for k,v in assignments.items()},query_counts=torch.from_numpy(a),photo_counts=torch.from_numpy(b),classes=source['classes']),O/(split+'.pt'))
    reports['splits'][split]=rows;print(split,json.dumps(rows),flush=True)
reports.update(label_assisted=True,retrieval_method=False,training=False,gradients=False)
reports['source_hashes']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in O.glob('*.py')}
reports['input_sha256']=hashlib.sha256((P/'prompt-emission-factorial/results.json').read_bytes()).hexdigest()
(O/'verification.json').write_text(json.dumps(reports,indent=2))
with zipfile.ZipFile(O/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(O.iterdir()):
        if f.suffix in ['.py','.pt','.json']:z.write(f,f.name)
raw=(O/'evidence.zip').read_bytes();print('EXPORT',json.dumps(dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())))

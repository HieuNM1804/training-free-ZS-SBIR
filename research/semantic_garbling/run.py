from pathlib import Path
import json,hashlib,zipfile
import numpy as np
import torch
from measure import distances,summarize,fixture
P=Path('/kaggle/working/clip-rank');O=P/'semantic-garbling-audit'
assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
source=P/'prompt-emission-factorial/results.json';d=json.loads(source.read_text())
full_source=P/'categorical-concept-control/emission-audit.json';full=json.loads(full_source.read_text())
reports=dict(fixture=fixture(),splits={})
for split,record in d.items():
    classes=record['classes'];raw={};rows={};max_error=0.
    for photo_bank in ['photo','drawing']:
        q=np.array([row['counts']['query_drawing'] for row in record['rows']])
        g=np.array([row['counts']['photo_'+photo_bank] for row in record['rows']])
        assert q.shape==g.shape==(len(classes),2,601)
        assert np.array_equal(q.sum(2),g.sum(2))
        qdist=[];gdist=[]
        for half in range(2):
            a,ea=distances(q[:,half]);b,eb=distances(g[:,half]);max_error=max(max_error,ea,eb)
            qdist.append(a);gdist.append(b)
        deltas=np.stack([a-b for a in qdist for b in gdist])
        name='drawing_'+photo_bank;rows[name]=summarize(deltas,classes)
        raw[name]=dict(query_counts=torch.from_numpy(q),photo_counts=torch.from_numpy(g),query_tv=torch.from_numpy(np.stack(qdist)),photo_tv=torch.from_numpy(np.stack(gdist)),differences=torch.from_numpy(deltas))
    a,ea=distances(np.array(full[split]['query_counts']));b,eb=distances(np.array(full[split]['photo_counts']))
    max_error=max(max_error,ea,eb);rows['all_sample_drawing_photo']=summarize((a-b)[None],classes)
    raw['all_sample_difference']=torch.from_numpy(a-b)
    rows['independent_tv_max_error']=max_error;reports['splits'][split]=rows
    torch.save(raw,O/(split+'.pt'));print(split,json.dumps(rows),flush=True)
reports.update(label_assisted=True,retrieval_method=False,training=False,gradients=False)
reports['inputs']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,full_source]}
reports['sources']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in O.glob('*.py')}
(O/'verification.json').write_text(json.dumps(reports,indent=2))
with zipfile.ZipFile(O/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(O.iterdir()):
        if f.suffix in ['.py','.pt','.json']:z.write(f,f.name)
raw=(O/'evidence.zip').read_bytes();print('EXPORT',json.dumps(dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())))

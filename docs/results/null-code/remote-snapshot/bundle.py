from pathlib import Path
import json,hashlib,zipfile
import numpy as np
import torch
from null_stats import summary,centered_unit,select
P=Path('/kaggle/working/clip-rank/sparse-null-code-audit')
assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
zero=torch.ones(2,50,768)
selected,error=select(zero)
assert all(torch.equal(v['kurtosis'],torch.zeros(2)) for v in selected.values())
assert torch.equal(centered_unit(zero),torch.zeros_like(zero))
verification={}
for split in ['sketchy_1','sketchy_2','tuberlin']:
    d=json.loads((P/(split+'.json')).read_text());x=torch.load(P/(split+'.pt'),weights_only=True)
    assert summary(x['roles']['sketch'],x['roles']['photo'],x['blank'])==d['layers']
    maximum=0.
    for role in ['sketch','photo']:
        for kind in ['maximum','median']:
            v=x['roles'][role][kind]['vector'][:4,8].numpy()
            direct=np.corrcoef(v.astype(np.float64))
            a=centered_unit(torch.from_numpy(v));actual=(a@a.T).numpy()
            maximum=max(maximum,float(abs(direct-actual).max()))
    assert maximum<2e-6
    compact={role:{kind:{k:v for k,v in values.items() if k!='vector'} for kind,values in r.items()} for role,r in x['roles'].items()}
    torch.save(compact,P/(split+'-compact.pt'))
    verification[split]=dict(statistics_replay=True,pearson_max_error=maximum,raw_sha256=hashlib.sha256((P/(split+'.pt')).read_bytes()).hexdigest(),checks=d['checks'])
verification['constant_vector_fixture']=True
(P/'verification.json').write_text(json.dumps(verification,indent=2))
with zipfile.ZipFile(P/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(P.iterdir()):
        if f.is_file() and (f.suffix in ['.json','.py','.log'] or f.name.endswith('-compact.pt')):z.write(f,f.name)
raw=(P/'evidence.zip').read_bytes();meta=dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())
(P/'export-meta.json').write_text(json.dumps(meta));print('EXPORT',json.dumps(meta))

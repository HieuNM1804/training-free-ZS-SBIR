from pathlib import Path
import sys,json,hashlib,zipfile
import torch
from analysis import report
P=Path('/kaggle/working/clip-rank/independent-encoder-diagnosis')
assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
checks={}
for split in ('sketchy_1','sketchy_2','tuberlin'):
    d=json.loads((P/(split+'.json')).read_text());x=torch.load(P/(split+'.pt'),weights_only=True)
    stats,arrays=report(x['embeddings'],dict(q=x['query_labels'],g=x['gallery_labels']))
    assert stats==d['stats'];assert d['parameter_hash_before']==d['parameter_hash_after']
    for direction,row in arrays.items():
        for name,value in row.items():assert torch.allclose(torch.from_numpy(value),x['auc'][direction][name],equal_nan=True,atol=0,rtol=0)
    old=torch.load(P.parent/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True)
    assert torch.equal(old['selected'],x['selected'])
    assert len(d['query_paths'])==768 and len(d['gallery_paths'])==2048
    small={k:v for k,v in x.items() if k!='embeddings'}
    torch.save(small,P/(split+'-compact.pt'))
    checks[split]=dict(statistics_replay_exact=True,parameter_hash=d['parameter_hash_before'],query_ids_exact=True,
        query_checks=d['query_checks'],gallery_checks=d['gallery_checks'],feature_archive_sha256=hashlib.sha256((P/(split+'.pt')).read_bytes()).hexdigest())
(P/'verification.json').write_text(json.dumps(checks,indent=2))
with zipfile.ZipFile(P/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(P.iterdir()):
        if f.is_file() and (f.suffix in ('.json','.py','.log') or f.name.endswith('-compact.pt')):z.write(f,f.name)
raw=(P/'evidence.zip').read_bytes();meta=dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())
(P/'export-meta.json').write_text(json.dumps(meta));print('EXPORT',json.dumps(meta))
"""Recheck archived Sketchy Ext-1 scores from per-query APs on CPU."""
from pathlib import Path
import csv, hashlib, io, json, tarfile
import numpy as np
root=Path(__file__).resolve().parent
p=root/'P08/docs/results/one-sketch'
d=p/'sq_full08'
sha=lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
for name,h in json.loads((p/'pre.json').read_bytes()).items():
    assert sha(root/'P08'/name)==h, name
s=json.loads((d/'summary.json').read_bytes())
assert sha(d/'paired.npz')==s['paired_sha256'] and sha(d/'audit.json')==s['audit_sha256']
z=np.load(d/'paired.npz',allow_pickle=False)
assert z['ap_all'].shape==(14179,49) and len(np.unique(z['sketches']))==14179
with (root/'P08/full08/fixed.csv').open(encoding='utf-8-sig') as f:
    table={r['baseline']+':'+r['pair']:float(r['ap_all']) for r in csv.DictReader(f)}
assert len(table)==48 and set(table)==set(z['modes'])-{'CLIP'}
for name,ap in zip(z['modes'],z['ap_all'].astype(float).mean(0)*100):
    if name!='CLIP': assert abs(ap-table[name])<1e-6, name
D=root/'FP49'
a=json.loads((D/'report.json').read_bytes())
for name in ['runtime','paired']:
    assert sha(D/(name+'.tgz'))==a[name]
with tarfile.open(D/'paired.tgz') as t:
    parts=[np.load(io.BytesIO(t.extractfile(f'{k}/paired.npz').read()),allow_pickle=False) for k in (0,1)]
assert np.array_equal(parts[0]['modes'],parts[1]['modes'])
assert set(a['scores'])==set(parts[0]['modes'])
ids=np.concatenate([v['sketches'] for v in parts])
assert len(ids)==len(set(ids))==14179
for j,field in enumerate(a['fields']):
    x=np.concatenate([v[field] for v in parts]).astype(float).mean(0)*100
    for key,val in zip(parts[0]['modes'],x):
        assert abs(val-a['scores'][key]['metrics'][j])<0.0001,(key,field,val)
print('Verified P08 and FP49 on 14,179 queries, including all 48 prompt rows and 9 FP49 controls.')

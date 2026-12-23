"""Read seven complete rows logged by role_orderbank without imputing missing runs."""
import json, numpy as np
from pathlib import Path
from hashlib import sha256
d=Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay'
f=d/'role_orderbank-partial.json'
assert sha256(f.read_bytes()).hexdigest()=='4a3a2a096eddb124f672a9f8bc007e5ec2f9b7d6dbf43c1ec79ca428f71a837a'
rows=[]
for i,line in enumerate(json.loads(f.read_text())):
    assert line.startswith(str(divmod(i%4,2)))
    a,err=line[7:].rsplit(' ',1);assert float(err)<1e-6
    rows.append(json.loads(a))
x=np.array(rows);assert x.shape==(7,4)
r=np.load(d/'role_metricshift.npz');z=np.load(d/'role_orderdomains.npz')
assert r['tags'][1]=='W0' and z['n'].sum()==14179
np.testing.assert_allclose(x[3],r['sums'][1].sum(0)/14179,atol=1e-6,rtol=0)
print('AP, P100, AP200, P200 | S-only minus P-only (no imputation)')
for tag,a in zip(['W0','U','z'],[x[:4],x[4:],z['sums'].sum(1)/14179]):
    print(tag, np.round(100*(a[2]-a[1]),5))
print('z minus U at each common assignment')
print(np.round(100*(z['sums'][:3].sum(1)/14179-x[4:]),5))

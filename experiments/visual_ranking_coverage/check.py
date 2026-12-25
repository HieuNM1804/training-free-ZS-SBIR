"""P196. Recompute from per-class paired totals, no model access."""
import json,hashlib,numpy as np
from pathlib import Path
r=Path('ket-qua/anh-anh/P196');p=r/'agg.npz'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='b6586902476f7747d917677646c90fdbbced961828af5a293a96e710e8c8504c'
with np.load(p)as z:data,n=z['data'],z['n']
assert data.shape==(2,25,4,19) and list(n.sum(1))==[14179,2291]
w=np.random.default_rng(42).multinomial(25,[1/25]*25,size=10000)
fields='ap source_first_lower five_lower win_gain loss_gain win_excess both_excess win_pct loss_pct pos_up neg_down pos_down neg_up both_gain net fixed broken enter leave'.split()
res={}
for i,t in enumerate(['all','hard']):
 b=res[t]={};d=n[i];boot=w@d
 for k,v in zip(['K-VK','KV-V','photo','sketch','photo-sketch'],[*data[i].transpose(1,0,2),data[i,:,2]-data[i,:,3]]):
  np.testing.assert_allclose(v[:,3]+v[:,4],v[:,13],atol=1e-9)
  row=b[k]={}
  for j,x in zip(fields,v.T):
   row[j]=[float(x.sum()/d.sum()),*np.quantile((w@x)/boot,[.025,.975]).tolist()]
  print(t,k,' '.join(j+'='+'/'.join('%0.3f'%f for f in row[j])for j in fields[:9]))
def good(field,group='all'):return all(res[group][k][field][1]>0 for k in ['K-VK','KV-V'])
checks=dict(H1=good('source_first_lower'),H2=good('five_lower'),H3=good('win_excess'),H4=res['all']['photo-sketch']['win_excess'][1]>0,H5=good('win_excess','hard'))
print(checks)
f=r/'decision.json';a=json.dumps(dict(scope='post hoc',checks=checks,estimates=res),indent=2,allow_nan=False).encode()
if f.exists():assert f.read_bytes()==a
else:f.write_bytes(a)

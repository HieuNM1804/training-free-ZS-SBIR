"""Post-scoring 2x2 audit. Run from workspace. Never supply evaluator output to a model."""
from pathlib import Path
import json, hashlib, numpy as np
D=Path('ket-qua/anh-anh/P203/segments');m=json.loads((D/'0/00100.json').read_bytes())
ix=[m['modes'].index(k) for k in ['FP','VisualCross','RFP','Best202']]
labels=[];ids=[];rows=[]
for f in sorted(D.glob('*/*.npz')):
 j=json.loads(f.with_suffix('.json').read_bytes());assert j['sha']==hashlib.sha256(f.read_bytes()).hexdigest() and j['modes']==m['modes']
 with np.load(f) as x:
  labels.extend(x['class_ids']);ids.extend(x['sketches']);rows.append(np.stack([x[k][:,ix].astype(float)*100 for k in ['ap_all','ap200','ap1_100','ap101_200','ap201_1000','ap1001_end']],1))
y=np.asarray(labels);assert len(rows)==142 and len(set(ids))==len(y)==14179 and len(set(y))==25
z=np.concatenate(rows);w=np.bincount(y);r=np.random.default_rng(42).multinomial(25,[.04]*25,size=10000)
def ci(a):
 n=np.bincount(y,weights=a);l,h=np.percentile((r@n)/(r@w),[2.5,97.5]);return [round(v,5) for v in [a.mean(),l,h]]+[int(sum(n>0))]
np.testing.assert_allclose(z[:,:,3].mean(0)[:2],[76.76303,79.48897],atol=.0001)
np.testing.assert_allclose(z[:,2:].sum(1),z[:,0],atol=.0001)
out={}
for u,x in zip(m['fields'][:1]+['ap200']+m['fields'][-4:],z.transpose(1,2,0)):
 a,b,c,d=x;A=c-a;B=d-b
 out[u]=dict(text_fp=ci(A),text_route=ci(B),interaction=ci(B-A),both_win=int(sum((A>0)&(B>0))),both_lose=int(sum((A<0)&(B<0))),fp_loss_route_win=int(sum((A<0)&(B>0))),fp_win_route_loss=int(sum((A>0)&(B<0))),oracle_switch=ci(np.maximum(a-d,0)),visual_both=ci(np.maximum(np.minimum(-A,-B),0)))
print(json.dumps(out,indent=1));p=Path('ket-qua/anh-anh/text-corners-p203.json');t=json.dumps(out,indent=2)+'\n'
if p.exists():assert t==p.read_text('utf8')
else:p.write_bytes(t.encode())

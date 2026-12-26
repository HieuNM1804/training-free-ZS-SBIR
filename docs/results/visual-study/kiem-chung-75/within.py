import json,contextlib,io,runpy,numpy as np
from pathlib import Path
p=Path(__file__).resolve().parent
with contextlib.redirect_stdout(io.StringIO()):data=runpy.run_path(str(p/'paired.py'))
A=data['A'];Y=data['Y'];q=data['Q'];w=data['boot'];n=np.bincount(Y)
assert Y.shape==(14179,) and len(np.unique(q))==len(q)
def estimate(x):
 s=np.bincount(Y,weights=x);bs=(w@s)/(w@n)
 return dict(mean=float(x.mean()),ci=np.percentile(bs,[2.5,97.5]).tolist(),per_class=(s/n).tolist(),positive=int((s>0).sum()))
results={};joint=[]
for old,new in [('FP','Space'),('Scale','Shape')]:
 r=A['R'+new]-A['R'+old];u=A['U'+new]-A['U'+old]
 key=old+'-'+new
 rev=(r[:,0]<0)&(u[:,0]>0);back=(r[:,0]>0)&(u[:,0]<0);joint.append(rev)
 assert np.allclose(np.mean(u[:,0]-r[:,0]),(np.mean(u[:,0])-np.mean(r[:,0])))
 results[key]=dict(R=estimate(r[:,0]),U=estimate(u[:,0]),interaction=estimate(u[:,0]-r[:,0]),reversal=estimate(100*rev),count=int(rev.sum()),opposite=int(back.sum()),net=estimate(100.*rev-100.*back),contribution=estimate((u[:,0]-r[:,0])*rev),source=estimate(u[:,7]-r[:,7]),top=estimate(u[:,1]-r[:,1]))
 v=results[key];print(key,v['count'],v['opposite'],[(k,round(v[k]['mean'],3),np.round(v[k]['ci'],3),v[k]['positive'])for k in ['interaction','reversal','contribution','source','top']]);
a=joint[0]&joint[1];results['both']=dict(n=int(a.sum()),share=estimate(100*a));print('both',a.sum(),a.mean(),results['both']['share']['ci']);(p/'within.json').write_text(json.dumps(results,indent=2))

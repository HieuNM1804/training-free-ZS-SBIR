from pathlib import Path
import json,hashlib,numpy as np,csv
D=Path('ket-qua/anh-anh/P125');R=D.parent/'P123';sha=lambda a:hashlib.sha256(a.read_bytes()).hexdigest();read=lambda f:json.loads(f.read_bytes());assert sha(D/'plan.md').startswith('cc2f64568d2b51a154b47e1e16fb5058')
a,b=[dict(np.load(R/f'obs{i}.npz')) for i in [0,1]];modes=read(R/'done0.json')['modes'];g=a['g'];assert np.array_equal(g,b['g'])
for i in (0,1):assert sha(R/f'obs{i}.npz')==read(R/f'done{i}.json')['sha']
allq={k:a[k]+b[k] for k in ('U','G','B','src')};assert np.array_equal(np.bincount(g,weights=allq['src']),a['counts'])
S=np.vstack((np.ones(25),1-np.eye(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)))
def ci(t):
 v=S@t/S.sum(1);return [v[0],*np.percentile(v[26:],[2.5,97.5]),min(v[1:26]),max(v[1:26]),int((t>0).sum())]
res={}
for h,d in enumerate([allq,a,b]):
 x=[]
 for y in range(25):
  i=g==y;r=d['src'][i].astype(float);n=r.sum();G=d['G'][:2][:,:,i];U=d['U'][:2][:,:,i];z=n*n-r@r;assert z>0
  x.append((n*U.sum(-1)-G@r)/z)
 v=np.stack(x,-1);row={}
 for j,k in enumerate(['cos','hit']):
  scale=[1,100][j];u=v[j]*scale;row[k]={key:ci(t) for key,t in zip(modes,u)}
  for s,t in [(4,3),(5,3),(1,3),(1,0),(1,5),(2,0)]:row[k][modes[s]+'-'+modes[t]]=ci(u[s]-u[t])
  if h==0:
   for name in row[k]:print(k,name,np.round(row[k][name][:3],6),row[k][name][-1]);
  else:print('half',h,k,row[k]['Qfix-NP'][0])
 row['byClass']=v.tolist();res[h]=row
res['pass']=all(res[0][k]['Qfix-NP'][2]<0 for k in ('cos','hit')) and all(res[h]['cos']['Qfix-NP'][0]<0 for h in [1,2]) and read(D.parent/'P124/ap_posthoc.json')['net']['mean_ci_loo'][1]>0
print('pass',res['pass'],'sources',np.count_nonzero(allq['src']));res['hash']=[sha(a) for a in (D/'plan.md',Path(__file__),R/'obs0.npz',R/'obs1.npz')];f=D/'decision.json';buf=json.dumps(res,indent=1).encode();assert not f.exists() or f.read_bytes()==buf;f.write_bytes(buf)

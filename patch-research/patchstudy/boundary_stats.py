from send import R,run
import csv,json,time
code='''from pathlib import Path
import hashlib,numpy as np,json
p=Path('/content/fp80_b32/patchstudy');log=(p/'boundary.log').read_text()
def _read(t,j):
 f=p/f'{t}_{j}.npz';assert hashlib.sha256(f.read_bytes()).hexdigest() in (p/(t+'.log')).read_text();return np.load(f,allow_pickle=False)
def _compare(j):
 z=_read('boundary',j);m=_read('matched',j);g=_read('geometry',j);a=z['ap'].astype(float);names=z['names'];n=len(a);touch=g['ap'][:,3]>0
 assert n==[14179,12694][int(j)-1] and all(np.array_equal(z['y'],e['y']) and z['rgb']==e['rgb'] for e in [g,m]);assert abs(a[:,[3,10]]-m['ap'][:,[4,5]]).mean()<.001
 k,ix=np.unique(z['y'],return_inverse=True);K=len(k);W=np.random.default_rng(42).multinomial(K,np.ones(K)/K,10000);N=np.bincount(ix);T=np.bincount(ix[touch]);den=W@N;dn=W@T
 def comp(key,v,c):
  d=v-c;u=np.bincount(ix,weights=d);b=np.bincount(ix[touch],weights=d[touch]);D=b-(u-b)*T/(N-T);return [j,key,n,v.mean(),c.mean(),d.mean(),*np.quantile(W@u/den,[.025,.975]),b.sum()/T.sum(),(b-D).sum()/T.sum(),D.sum()/T.sum(),*np.quantile(W@D/dn,[.025,.975])]
 tests=[comp('rim_vs_'+names[i],a[:,3],a[:,i]) for i in range(10,22)];tests.append(comp('rim_vs_average',a[:,3],a[:,10:].mean(1)))
 for i in [4,5,6,7,8,9]:tests.append(comp(names[i]+'_vs_rim',a[:,i],a[:,3]))
 return tests
if 'DONE' in log:print('RESULT'+json.dumps(_compare('1')+_compare('2')))
else:print(log[-400:])'''
for seq in range(22):
 result=run(code,'Boundary reference controls')
 if 'RESULT' in result:
  rows=json.loads(result.split('RESULT')[-1]);assert len(rows)==38
  with (R/'boundary_paired.csv').open('w',newline='') as f:
   w=csv.writer(f);w.writerow('split contrast n treatment control gain lower upper touch other interaction low high'.split());w.writerows(rows)
  for u in rows:
   if 'seed' not in u[1]:print(*u[:2],*[round(x,3) for x in u[3:]])
  break
 print(result[-115:],flush=True)
 if 'Error' in result:break
 time.sleep(16)

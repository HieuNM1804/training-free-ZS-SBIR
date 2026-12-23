from pathlib import Path
import hashlib,json,numpy as np
root=Path(__file__).resolve().parents[2]
p=root/'experiments/paired_prompt';d=root/'docs/results/paired-prompt'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
lock=json.loads((p/'vote-lock.json').read_bytes());h=sha(p/'vote-lock.json')
assert h=='23cb0d22777e471316f973836e63555d0a58a4d4e4d114de7116ceda9ac796a0'
for f,v in lock['files'].items():assert sha(root/f)==v,f
rows=[]
for k in ['sketchy_1','sketchy_2','tuberlin']:
 f=d/(k+'.json');z=json.loads(f.read_bytes())
 assert z['lock']==h and z['split']==k and z['modes']==lock['modes'] and z['max_error']<1.e-6
 if k!='sketchy_1':assert z['coverage']==lock['coverage'][k]
 else:assert [z['coverage'][r]['count'] for r in ['sketch','photo']]==[14179,17100]
 x=np.array(z['scores'])*100;rows.append(x);assert x.shape==(4,2) and np.all((0<=x)&(x<=100))
 np.testing.assert_allclose(np.array(z['deltas'])[:,0]*100,x[1,0]-x[:,0],atol=1.e-7)
 print(k,sha(f),x.tolist(),z['max_error'],z['seconds'],z['peak'],z['deltas'])
for i in [0,1]:
 a=np.load(d/f'goal23_vote{i}.npz');assert a['code']==sha(p/'vote_run.py') and a['pool']==sha(p/'vote.py') and a['err'].max()<1e-6
 b=np.load(d/f'goal23_shared{i}.npz');assert b['code']==sha(p/'shared.py') and b['cache']==a['cache'] and b['err'].max()<1e-6
 if not i:
  diff=a['result'][0,:,:2].mean(0,dtype=float)*100-rows[0][1];print('cache minus RGB',diff)
  np.testing.assert_allclose(rows[0][1],a['result'][0,:,:2].mean(0,dtype=float)*100,rtol=0,atol=.01)
  t=np.load(d/'ties23.npz');assert t['code']==sha(p/'ties.py')
  v=t['info'];assert (v[:,3]==v[:,4]).all();print('added',np.mean(v[:,3]-v[:,0]),'tie differences',int((v[:,0]!=v[:,1]).sum()))
print('mean AP',np.mean(rows,axis=0)[:,0]);print('delta',np.array(rows)[:,1,0]-np.array(rows)[:,0,0])

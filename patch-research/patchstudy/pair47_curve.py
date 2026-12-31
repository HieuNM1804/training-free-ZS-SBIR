from strokegrid_status import R,remote
import hashlib,json
src='''
from pathlib import Path
import numpy as np,hashlib,json
root=Path('/content/fp80_b32/patchstudy')
for j in '12':
 p=root/f'pair47_{j}.npz';z=np.load(p);ap=z['ap'].astype(float);fp=ap[:,0]
 order=np.argsort(-z['cos'],kind='stable',axis=1);s=np.take_along_axis(ap[:,1:],order,axis=1)
 best=np.maximum.accumulate(s,1);oracle=np.maximum(best,fp[:,None]);mx=best[:,-1]
 g=(s[:,0]>s[:,1]);l=(s[:,0]<s[:,1]);allpairs=(s[:,0]!=s[:,1])
 out=dict(sha=hashlib.sha256(p.read_bytes()).hexdigest(),n=len(fp),first_second=[g.sum().item(),l.sum().item(),allpairs.sum().item()],fp=fp.mean(),rows=[])
 for k in (1,2,3,4,5,8,12,49):
  cand=s[:,:k];v=best[:,k-1];gate=oracle[:,k-1]
  out['rows'].append([k,v.mean(),gate.mean(),cand.mean(),(v>fp).mean(),((v>fp)&(cand.min(1)<=fp-10)).mean(),np.maximum(0,v-fp).mean(),(gate-(fp+5)).mean()])
 text=json.dumps(out);print('CURVE',j,hashlib.sha256(text.encode()).hexdigest(),text)
'''
v=remote('exec('+repr(src)+',{})','Nearest candidates diagnostic')
for line in v.splitlines():
 if not line.startswith('CURVE '):continue
 _,j,h,text=line.split(' ',3);assert hashlib.sha256(text.encode()).hexdigest()==h
 d=json.loads(text);comp=json.loads((R/f'pair47_{j}.json').read_text());assert d['sha']==comp['sha256']
 assert abs(d['rows'][0][1]-comp['nearest']['ap'])<1e-6 and abs(d['rows'][-1][1]-comp['oracle'])<1e-6
 dest=R/f'pair47_curve_{j}.json';value=json.dumps(d,indent=2);assert not dest.exists() or dest.read_text()==value
 dest.write_text(value);print(j,d['first_second']);print(*[[round(x,4) for x in row] for row in d['rows']],sep='\n')
for j in '12':assert (R/f'pair47_curve_{j}.json').exists(),v[-500:]

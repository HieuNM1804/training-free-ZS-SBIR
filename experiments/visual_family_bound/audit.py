"""Post hoc only. Extract matched AP from validated Ext-1 reports."""
from pathlib import Path
import numpy as np,json,re,hashlib
D=Path('ket-qua/anh-anh');out=D/'P183';rd=lambda p:json.loads(p.read_bytes());sha=lambda b:hashlib.sha256(b).hexdigest()
runs=[108,109,110,111,112,115,119,120,131,133,139,144,147,148,151,166,171,175,176,178,182]
N=14179;fields={};series=[];names=[];record={}
for run in runs:
 home=D/f'P{run}';report=rd(home/'validation.json');assert report['N']==N
 seen=np.zeros(N,int);keys=[]
 for device,shard in enumerate(report['shards']):
  assert shard['exit']==0
  files=sorted((home/'segments'/str(device)).glob('*.npz'));assert len(files)==71
  for ix,f in enumerate(files):
   m=rd(f.with_suffix('.json'));assert shard['segments'][ix]==m['sha']==sha(f.read_bytes())
   if not keys:
    keys=m['modes'];mat=np.empty((N,len(keys)),float);assert keys[:2]==['CLIP','FP']
   assert keys==m['modes'];a=slice(2*m['start']+device,2*m['stop']+device,2);seen[a]+=1
   zkey=(device,ix);key=(m['query_sha'],m['gallery_sha'],m['classes'])
   with np.load(f,allow_pickle=False) as z:
    if run==runs[0]:fields[zkey]=(key,z['class_ids'],z['sketches'],a)
    prior,cl,sk,sl=fields[zkey];assert sl==a and prior==key
    assert np.array_equal(cl,z['class_ids']) and np.array_equal(sk,z['sketches']);mat[a]=z['ap_all']
 assert (seen==1).all() and np.isfinite(mat).all() and mat.min()>=0 and mat.max()<=1.000001
 if series:np.testing.assert_allclose(mat[:,:2],series[0][:,:2],rtol=0,atol=2e-6)
 series.append(mat);names.extend([f'{run}/{k}' for k in keys]);record[str(run)]=sha((home/'validation.json').read_bytes())
 print(run,len(keys),flush=True)

y=np.empty(N,int);ids=np.empty(N,object)
for _,cl,sk,sl in fields.values():y[sl]=cl;ids[sl]=sk
assert len(set(ids))==N
_,src,cnt=np.unique([re.sub(r'-[0-9]+[.]png$','',s) for s in ids],return_inverse=True,return_counts=True)
assert len(cnt)==2500 and all(len(set(y[src==i]))==1 for i in range(len(cnt)))
allap=100*np.column_stack(series);sham=allap[:,names.index('115/Psham')]
assert abs(sham.mean()-70.35256913)<1.e-6
for k in ('FP','CLIP','Psham'):
 x=allap[:,[s.endswith('/'+k) for s in names]];assert np.ptp(x,axis=1).max()<.00021

def group(x,g):
 sums=np.zeros((g.max()+1,x.shape[1]),float);np.add.at(sums,g,x)
 return (sums.max(1)/np.bincount(g))[g]
def measure(x):
 q=x.max(1);c=group(x,y);s=group(x,src);r=100-q
 assert q.sum()+1e-7>=s.sum()>=c.sum()-1.e-7 and c.sum()>=sham.sum()-1.e-7
 return np.stack([sham,c,s,q,r*(q<50),q<50],1)
sub=allap[:,[k.split('/')[0] in ('115','182') for k in names]]
X=np.stack([measure(x) for x in (allap,sub)],1)
sums=np.zeros((25,2,6));np.add.at(sums,y,X)
np.savez_compressed(out/'agg.npz',n=np.bincount(y),data=sums)
info=dict(runs=record,names=names,rows=len(names),subset=sub.shape[1],segments=142*len(runs),distinct_ap_columns=len(set(sha(t.tobytes()) for t in allap.T)),query_count=N,sources=len(cnt))
(out/'source.json').write_bytes((json.dumps(info,indent=2)+chr(10)).encode());print(info['distinct_ap_columns'],len(names))

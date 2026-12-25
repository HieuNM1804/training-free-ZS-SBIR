import numpy as np,hashlib,json,re
from pathlib import Path
D=Path('ket-qua/anh-anh');d=D/'P197';r=D/'P194';t={}
sha=lambda b:hashlib.sha256(b).hexdigest()
read=lambda p:json.loads(p.read_bytes())
f=r/'validation.json';assert sha(f.read_bytes())=='02c1ce1f86179637fdf52821ca55eac0d6d0ebf0769a107207d3b198744a1fa1'
for v in read(f)['shards']:
 for p,h in zip(sorted((r/'segments'/str(v['shard'])).glob('*.npz')),v['segments'],strict=True):
  assert sha(p.read_bytes())==h
  with np.load(p)as z:t.update(zip(z['sketches'],z['ap_all'].astype(float)*100))
ids=sorted(t);assert sha('\n'.join(ids).encode())=='2ceb483d56e3367320ce7c4df566fa72fc73595c260dd4e963d4ef4f7b175b12'
src=np.array([re.sub(r'-\d+\.png$','',x)for x in ids]);cls=np.unique([x.split('/')[1] for x in ids],return_inverse=True)[1]
ap=np.stack([t[k]for k in ids]);delta=ap[:,[7,6,12,10]]-ap[:,[9,8,13,11]]
cap=ap[:,[4,6,7]].max(1)-ap[:,4];data=[];n=[]
for y in range(25):
 m=[];ss=[];same=[];rev=[]
 for key in np.unique(src[cls==y]):
  a=delta[src==key];k=len(a)
  if k<2:continue
  u=np.triu_indices(k,1);prod=a[u[0]]*a[u[1]]
  m.append(a.mean(0));ss.append((a*a).mean(0));same.append(prod.mean(0));rev.append((prod<0).mean(0))
 i,j=np.triu_indices(len(m),1);base=(np.array(m)[i]*np.array(m)[j]).mean(0)
 data.append([np.mean(same,0)-base,np.mean(ss,0)-base,np.mean(rev,0)])
 n.append([len(m),sum(cls==y),cap[cls==y].sum()])
assert sum(x[0]for x in n)==2499

seen=set();grams=[]
for num,per,h in [(154,25,'1f19449504cd9d8db8eb52a24ba0956e04ca727aa5e580cf937cd31d072bc3e1'),(157,20,'59591eb5da4af74dddb0952da2dd172a784d96147e90536b37c3f2411f05f2a8')]:
 path=D/f'P{num}/observed.json';assert sha(path.read_bytes())==h
 obs=read(path);sel=np.array([i for i,v in obs]);u=src[sel];assert not seen.intersection(u);seen.update(u)
 assert len(np.unique(u))==25*per and (u[::2]==u[1::2]).all()
 np.testing.assert_array_equal(cls[sel],np.repeat(np.arange(25),per*2))
 x=np.column_stack([np.array([v[:2]for i,v in obs]),delta[sel,3],delta[sel,2],ap[sel,4]])
 e=(x[::2]-x[1::2]).reshape(25,per,5)
 grams.append(np.einsum('bni,bnj->bij',e,e))
np.testing.assert_allclose(delta.mean(0),[3.06296,3.33003,2.94406,.48483],atol=.00001)
arrays=dict(data=np.array(data),n=np.array(n),z=np.array(grams));out=d/'agg.npz'
if out.exists():
 with np.load(out)as v:
  for name,x in arrays.items():np.testing.assert_array_equal(v[name],x)
else:np.savez_compressed(out,**arrays)
print('sources',len(seen),'shape',arrays['data'].shape,'cap',cap.mean())

from pathlib import Path
import hashlib,json,numpy as np
root=Path('ket-qua/anh-anh');r=root/'P113b';out=root/'P146';rd=lambda p:json.loads(p.read_bytes());val=rd(r/'validation.json');ids=[];y=[];rows=[]
for g in (0,1):
 files=sorted((r/f'segments/{g}').glob('*.npz'));hs=val['shards'][g]['segments'];assert len(files)==len(hs)==71
 for f,h in zip(files,hs):
  assert hashlib.sha256(f.read_bytes()).hexdigest()==h
  with np.load(f) as z:
   x=z['path_data'];ids.extend(z['sketches']);y.extend(z['class_ids']);rows.append(x)
assert len(set(ids))==len(ids)==14179
x=np.concatenate(rows);H=np.random.default_rng(42).multinomial(25,[1/25]*25,size=10000);W=np.vstack((np.ones(25),H,1-np.eye(25)))
def ratio(a,b):
 n=W@np.bincount(y,weights=a);d=W@np.bincount(y,weights=b);assert min(d)>0;return n/d
def ci(v):return [v[0],*np.quantile(v[1:10001],[.025,.975]),v[-25:].min(),v[-25:].max()]
def D(v):return v[:,5]-v[:,9]-v[:,10]-v[:,4]+v[:,7]+v[:,8]
res={};ref=rd(root/'P145/decision.json')
for name,z in [('all',x.sum(1)),('1-200',x[:,0]),('201-1000',x[:,1]),('1001+',x[:,2])]:
 m=z[:,33:37,1::2].reshape(-1,2,8);den=m.sum(-1);np.testing.assert_allclose(den.sum(1),z[:,0,5],atol=1e-7);np.testing.assert_allclose(m[:,:,7].sum(1),z[:,0,7],atol=1e-7)
 a=m[:,:,7];b=m[:,:,4:6].sum(2);c=m[:,:,2:4].sum(2);g={}
 for k,n in [('persist',a),('flip',b),('recover',c),('net',b-c)]:
  v=[100*ratio(n[:,i],den[:,i]) for i in range(2)];g[k]=dict(clip_wrong=ci(v[1]),other=ci(v[0]),delta=ci(v[1]-v[0]))
 g['tie_mass']=100*z[:,[1,4,5,6],3].sum()/len(y);g['loss']=100*den.mean(0);g['tie_percent_bound']=100*g['tie_mass']/g['loss'].min()
 P=D(z[:,17:33,5]);M=D(z[:,1:17,5]);p=ratio(P,z[:,0,7]);q=ratio(M-P,z[:,0,5]-z[:,0,7]);g['Ddiff']=ci(p-q)
 if name=='all':
  for v,k in [(p,'persistent'),(q,'rest')]:np.testing.assert_allclose(ci(v),ref[k]['D'],atol=1e-9)
 res[name]=g;print(name,{k:np.round(v['delta'][:3] if isinstance(v,dict) else v,6).tolist() for k,v in g.items()})
g=res['all'];res['passes']=bool(min(g['persist']['delta'][1:])>0 and max(g['flip']['delta'][1:])<0);print(res['passes'],g['persist'],g['flip']);(out/'decision.json').write_text(json.dumps(res,default=lambda v:v.tolist(),indent=2))

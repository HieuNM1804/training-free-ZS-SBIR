from pathlib import Path
import numpy as np,json,hashlib
r=Path('ket-qua/anh-anh/P167');rd=lambda f:json.loads(f.read_bytes());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
f=r/'agg.npz';s=rd(r/'source.json');assert [f.stat().st_size,sha(f)]==s['receipt'] and sha(Path(__file__).with_name('audit.py'))==s['audit']
z=np.load(f);a=z['data'];assert a.shape==(25,2,4,2,18) and np.isfinite(a).all() and z['max_error']<2e-6
n=z['n'];assert sum(n)==14179 and min(n)>0
np.testing.assert_allclose(a[:,:,:,0,0].sum(0)/14179,np.tile(1-z['ap'],(2,1)),atol=2e-6)
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
def stat(x):return np.round([x[0],*np.quantile(x[1:],[.025,.975])],7).tolist()
ans={'max_error':float(z['max_error']),'ap':(100*z['ap']).tolist()}
for l,key in enumerate(['all','deep']):
 t=(B@a.mean(1)[:,:,l].reshape(25,-1)).reshape(-1,4,18).transpose(1,2,0);d={}
 for k,name in enumerate(['CLIP','NP','FP','Psham']):
  v=t[k];den=v[2]-v[3];assert min(den)>0;np.testing.assert_allclose(den,v[4:8].sum(0),rtol=1e-8)
  out={c:stat(100*u/den)for c,u in zip('QPNI',v[4:8])};d[name]=out
  out.update({c:stat(100*v[j]/v[0])for j,c in enumerate(['qMean','pMean','nMean','Cpos','noI','noQ','photoMean'],11)})
  out.update(loss=stat(100*v[0]/(B@n)),tie=stat(100*v[1]/v[0]),missing=stat(100*(1-v[8]/v[0])),same=stat(100*v[9]/v[8]),other=stat(100*v[10]/v[8]),H1=stat(100*(v[4]-v[7])/den),H2=stat(100*(v[5]-v[6])/den),H4=stat(100*(v[10]-v[9])/v[8]))
 ans[key]=d
d=ans['deep']['Psham'];ans['passed']=[d[c][1]>threshold for c,threshold in zip(['H1','H2','same','H4'],[0,0,50,10])]
print(ans);(r/'decision.json').write_bytes((json.dumps(ans,indent=2)+'\n').encode())

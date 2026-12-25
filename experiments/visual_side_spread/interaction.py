from pathlib import Path
import json,hashlib,numpy as np
r=Path('ket-qua/anh-anh/P175');read=lambda f:json.loads(f.read_bytes());v=read(r/'validation.json');p=read(r/'paired.json')
A=[];Y=[]
for sh in v['shards']:
 fs=sorted((r/'segments'/str(sh['shard'])).glob('*.npz'));assert len(fs)==len(sh['segments'])==71
 for f,h in zip(fs,sh['segments']):
  assert hashlib.sha256(f.read_bytes()).hexdigest()==h
  with np.load(f)as z:
   A.append(z['ap_all'].astype(float)*100);Y.append(z['class_ids'])
x=np.vstack(A);y=np.concatenate(Y);assert x.shape==(14179,11)
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
def st(z):
 num=np.bincount(y,weights=z);t=(B@num)/(B@np.bincount(y));return [t[0],*np.quantile(t[1:],[.025,.975]),int((num>0).sum())]
out={};q=x[:,6]-x[:,7]-x[:,8]+x[:,2];g=x[:,5]-x[:,9]-x[:,10]+x[:,2]
for k,w in {'Q':q,'P':g,'P-Q':g-q,'ScaleAfterQdir':x[:,6]-x[:,7],'ScaleAfterPdir':x[:,5]-x[:,9],'Qscale-Pscale':x[:,8]-x[:,10],'Qdir-Pdir':x[:,7]-x[:,9]}.items():out[k]=st(w)
for k0,k1,i,j in [('Pdir','Pscale',9,10),('Qdir','Qscale',7,8)]:
 np.testing.assert_allclose(st(x[:,i]-x[:,j])[:3],[p[k0+'-'+k1]['ap']['mean'],*p[k0+'-'+k1]['ap']['ci95']],atol=1e-9)
(r/'interaction.json').write_bytes((json.dumps(out,indent=2)+'\n').encode());print(out)

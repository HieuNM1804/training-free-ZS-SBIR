from pathlib import Path as P
import numpy as np,csv,hashlib
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['ext','group','effect','pairs','mean','lo','hi','wins','C']]
for k in (0,1):
 a=np.load(f'../P947/p947b{k}.npz');b=np.load(f'../P933/p934{k}.npz');g=np.load(f'../P940/p940b{k}.npz');r=np.load(f'../P376/{k}.npz');z=np.load(f'../P865/p865b{k}.npz');u=np.load(f'../P302/{k}.npz');ix=a['idx'];y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));w=a['W'].astype(int);assert sha('../P947/p947b.py')==str(a['code']) and sha(f'../P933/p934{k}.npz')==str(a['ref']) and np.array_equal(w,b['tops'][:,0]) and all(np.array_equal(y,t['y'][ix])for t in [u,z,r]) and np.array_equal(ix,g['idx']) and np.max(a['err'])<2e-5
 diff=lambda x:x[...,::2]-x[...,1::2]
 h=z['ap'][ix].max(1)<.5;dd=diff(g['own'].astype(float));v=diff(u['ap'][:,w,y[:,None]].mean(0).astype(float));good=(w!=r['w'][ix,None]).reshape(len(y),16,2).all(2);near=abs(dd[:,0])*90<=.1
 A=a['A'].astype(float)*100;B=A[:,0,None];l=A[:,1:17];t=A[:,17:];D=l-t;print(k+1,'base',B.mean(),'replay',a['inv'].sum(),np.max(a['errs']),'kderr',a['err'])
 for name,f in [('near',good&near),('hard',good&near&h[:,None]),('far',good&~near)]:
  def emit(key,x,d=None):
   m=lambda x:np.bincount(y,x,minlength=C)
   p,n=(m(x),m(np.ones(len(y)))) if d is None else (m((x*f).sum(1)),m((d*f).sum(1)))
   o=[k+1,name,key,f.sum(),p.sum()/n.sum(),*np.nanpercentile(p[sel].sum(1)/n[sel].sum(1),[2.5,97.5]),(p>0).sum(),C];rows.append(o);print(*o[:4],np.round(o[4:7],4))
  Z=np.load(f'p955{k}.npz');assert str(Z['code'])==sha('p955.py') and str(Z['ref'])==sha(f'../P952/p952b{k}.npz') and np.array_equal(w,Z['W']) and np.array_equal(ix,Z['idx']) and Z['err'].max()<1e-8
  vote=np.sign(diff(Z['stats']));assert np.max(abs(dd[:,0]*90-diff(Z['stats'][:,4])))<.0001
  if name=='near':print('cost',Z['elapsed'],Z['peak'],Z['err'].max())
  for key,x in zip(['residual','shuffled','raw','grid','DD'],vote.transpose(1,0,2)):emit(key,50*(abs(D)+D*x),abs(D))
  emit('gain_shuffle',50*D*(vote[:,0]-vote[:,1]),abs(D));emit('gain_dd',50*D*(vote[:,0]-vote[:,4]),abs(D))
with open('effects955.csv','w',newline='')as fp:csv.writer(fp).writerows(rows)

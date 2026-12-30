from pathlib import Path as P
import csv,hashlib,numpy as np,json
sha=lambda x:hashlib.sha256(P(x).read_bytes()).hexdigest()
rows=[['ext','sample','component','value','lo','hi','pos_classes']]
for k in range(2):
 a=np.load(f'p989{k}.npz');r=np.load(f'../P984/p984{k}.npz');y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert a['code']==sha('p989.py')and a['ref']==sha(f'../P984/p984{k}.npz')and all(np.array_equal(a[i],r[i])for i in ('y','idx'))
 v,ll,nl,ln,nn=a['R'].transpose(2,0,1,3);D=nn-v;old=r['parts'][:,:,3];assert np.allclose(D,old,rtol=0,atol=1e-7);q=old[::-1]>0;neg=y[:,None]!=np.arange(C);m=np.stack([ll-v,(nl-ll+nn-ln)/2,(ln-ll+nn-nl)/2]);assert np.max(abs(m.sum(0)-D))<1e-10
 print('cost',k,a['elapsed'],a['peak'],a['err']);save=[]
 for name,mask in [('rise',q),('rest',(neg&~q)&q.any(2,keepdims=True)),('all',np.broadcast_to(neg,D.shape))]:
  p=(m*mask).sum(3).mean(1);save.append(p);w=p.sum(0)
  def report(label,d,b=np.ones(len(y))):
   B=lambda u:np.bincount(y,u,minlength=C);u=B(d)*100;n=B(b);val=u[sel].sum(1)/n[sel].sum(1);row=[1+k,name,label,u.sum()/n.sum(),*np.percentile(val,[2.5,97.5]),sum(u>0)];rows.append(row);print(*row[:3],np.round(row[3:],5))
  report('total',w)
  for h,t in enumerate(['projection','sketch','photo']):
   report(t,p[h]);
   if name=='rise':report(t+'_share',p[h],w)
  if name=='rise':
   for j,l in [(0,1),(0,2),(1,2)]:report(f'{j}-{l}',p[j]-p[l])
 np.savez_compressed(f'audit989{k}.npz',idx=a['idx'],y=y,parts=save)
with open('effects989.csv','w',newline='')as f:csv.writer(f).writerows(rows)

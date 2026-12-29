from pathlib import Path
import numpy as np, hashlib,csv
out=[['split','donor','measure','cases','queries','estimate','low','high','wins']]
for k in (0,1):
 f=np.load(f'p846{k}.npz');q=np.load(f'../P829/p836b{k}.npz');r=np.load(f'../P808/p813{k}.npz');a=np.load(f'../P302/{k}.npz')
 assert all(np.array_equal(q[j],f[j])for j in ('ids','src','y')) and f['code']==hashlib.sha256(Path('p846.py').read_bytes()).hexdigest()
 w=f['words'].astype(int);s=f['stats'].astype(float);y=f['y'].repeat(2);n=len(w);assert np.array_equal(a['y'][f['ids'].ravel()],y)
 print('checks',k,n,(w[:,:32]!=r['checks'][:,32:64]).sum(),np.isfinite(s).all(),s.min((0,2)),s.max((0,2)))
 assert np.isfinite(s).all() and np.array_equal(w[:,:32],r['checks'][:,32:64])
 m=w[:,32:];v=s[:,1:,32:];ap=a['ap'].mean(0)[m,y[:,None]]*100;ix=np.random.default_rng(42).integers(max(y)+1,size=(10000,max(y)+1))
 for tag,h in [('same',np.arange(n)^1),('other',(np.arange(n).reshape(-1,20,2)[:,np.roll(np.arange(20),1),::-1]).ravel())]:
  assert np.array_equal(y,y[h]);present=(m[:,:,None]==w[h,None,:32]).any(2).astype(float);d=present[:,::2]-present[:,1::2];num=abs(d).sum(1);ok=num>0
  def report(name,x):
   z=x.sum(1)/np.maximum(num,1);tot=np.bincount(y,weights=z*ok);den=np.bincount(y,weights=ok);b=den[ix].sum(1);ci=np.percentile((tot[ix].sum(1)/np.maximum(b,1))[b>0],[2.5,97.5]);row=[k+1,tag,name,int(num.sum()),int(ok.sum()),z[ok].mean(),*ci,int((tot>0).sum())];out.append(row);print(k+1,tag,name,*row[3:5],np.round(row[5:],3))
  def win(x):return 50*(np.sign(x[:,::2]-x[:,1::2])*d+abs(d))
  for j,key in enumerate(['aligned','shift','energy','signed']):report(key,win(v[:,j]))
  report('rank',50*(d+abs(d)));report('over_shift',win(v[:,0])-win(v[:,1]));report('oneword_AP',d*(ap[:,::2]-ap[:,1::2]));report('oneword_win',win(ap))
with open('results.csv','w',newline='')as g:csv.writer(g).writerows(out)

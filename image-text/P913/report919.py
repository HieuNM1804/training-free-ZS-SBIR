from pathlib import Path as P
import numpy as np,hashlib,csv
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['ext','subset','anchor','n','classes','triples','metric','value','lo','hi']]
for k,n in enumerate([25,21]):
 a=np.load(f'p919{k}.npz');b=np.load(f'p915{k}.npz');c=np.load(f'p918{k}.npz');y=b['y'];i=b['idx'];rank=np.load(f'../P376/{k}.npz')['ranks'][i].min(1);assert str(a['src'])==sha(f'p918{k}.npz') and str(a['code'])==sha('p919.py') and (a['n'][:,0]<=c['n'][:,0]).all()
 assert sha(f'p919{k}.npz')==['7c07863e18333edc164da676a164e069c443fef109addb8dad5e3ada1fec499e','d0a029f685e6b567f752377fbc3647e4770608f1169c590d21e1bd804b490649'][k]
 idx=np.random.default_rng(42).integers(n,size=(10000,n))
 for j,key in enumerate(['all','DD200']):
  for label,mask in [('all',y>=0),('below32',rank>32),('top32',(rank>0)&(rank<=32))]:
   ok=mask&(a['n'][:,j]>0);w=np.bincount(y[ok],minlength=n);den=w[idx].sum(1);valid=den>0;V=a['W'][ok,j];assert np.isfinite(V).all()
   for l,v in zip('log win postlog postwin prelog prewin dlog dwin'.split(),[*V.T,V[:,0]-V[:,4],V[:,1]-V[:,5]]):
    u=np.bincount(y[ok],weights=v,minlength=n);row=[k+1,label,key,int(ok.sum()),sum(w>0),a['n'][ok,j].sum(),l,v.mean(),*np.percentile(u[idx].sum(1)[valid]/den[valid],[2.5,97.5])];rows.append(row)
    if label!='top32' and l.endswith('win'):print(*row[:4],l,*np.round(row[-3:],5))
with open('rematched919.csv','w',newline='')as f:csv.writer(f).writerows(rows)

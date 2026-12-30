import numpy as np,csv,hashlib
from pathlib import Path as P
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['ext','anchor','stratum','scope','q','classes','triples','metric','value','lo','hi']]
for k,n in enumerate([25,21]):
 a=np.load(f'p920{k}.npz');b=np.load(f'p915{k}.npz');assert str(a['code'])==sha('p920.py') and str(a['src'])==sha(f'p918{k}.npz');y=b['y'];r=np.load(f'../P376/{k}.npz')['ranks'][b['idx']].min(1);idx=np.random.default_rng(42).integers(n,size=(10000,n));v=a['W'];m=a['n'];assert np.nanmax(abs(v[:,:,0]))<1e-10 and (m[:,::2]>=m[:,1::2]).all()
 for j,anchor in [(0,'visual'),(2,'logit')]:
  for g,q in [('all',y>=0),('below32',r>32),('in32',(r>0)&(r<=32))]:
   for scope in ['all','top200','matchedTail','head-tail']:
    a0=m[:,j];h=m[:,j+1];tail=a0-h;ok=q&(a0>0) if scope=='all' else q&(h>0)
    if scope in ('matchedTail','head-tail'):ok&=tail>0
    u=v[ok,j];b0=v[ok,j+1];w=np.bincount(y[ok],minlength=n);den=w[idx].sum(1);keep=den>0
    if scope=='top200':u=b0
    if scope in ('matchedTail','head-tail'):
     u=(a0[ok,None]*u-h[ok,None]*b0)/tail[ok,None]
     if scope=='head-tail':u=b0-u
    assert np.isfinite(u).all()
    for name,val in zip('norm residual shuffled dot residualWin shuffledWin dotWin winGap'.split(),[u[:,1],u[:,2],u[:,3],u[:,4],u[:,7],u[:,8],u[:,9],u[:,7]-u[:,8]]):
     v0=np.bincount(y[ok],weights=val,minlength=n);row=[k+1,anchor,g,scope,ok.sum(),sum(w>0),[a0,h,tail,tail][['all','top200','matchedTail','head-tail'].index(scope)][ok].sum(),name,val.mean(),*np.percentile(v0[idx].sum(1)[keep]/den[keep],[2.5,97.5])];rows.append(row)
     if g!='in32' and name in ('residualWin','dotWin'):print(*row[:5],name,*np.round(row[-3:],4))
with open('parts920.csv','w',newline='')as f:csv.writer(f).writerows(rows)

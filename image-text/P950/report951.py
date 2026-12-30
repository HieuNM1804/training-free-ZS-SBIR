import numpy as np, hashlib,csv
from pathlib import Path as P
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['ext','subset','metric','mean','lo','hi']]
for k in (0,1):
 a=np.load(f'../P947/p948{k}.npz');b=np.load(f'p950{k}.npz');r=np.load(f'../P376/{k}.npz');g=np.load(f'../P940/p940b{k}.npz');ix=a['idx'];y=a['y'];w=a['W'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C))
 assert str(b['code'])==sha('p950.py') and str(b['ref'])==sha(f'../P947/p948{k}.npz') and all(np.array_equal(a[t],b[t])for t in ('y','idx','group','W')) and np.array_equal(ix,g['idx']) and max(b['err'])<2e-5
 print('cost',k,b['elapsed'],b['peak']); A=a['A'].astype(float)*100;D=A[:,:,1:17]-A[:,:,17:];T=b['single'][::-1,np.newaxis][:,0][:,np.searchsorted(b['ids'],w)].transpose(1,0,2,3);E=T[:,:,::2]-T[:,:,1::2];Z=T[:,:,::2]+T[:,:,1::2];m=y[:,None,None,None]==np.arange(C);S=np.sign(E);v=(S*m).sum(-1);j=np.where(m,-1,Z).argmax(-1);wrong=np.take_along_axis(S,j[...,None],-1)[...,0];avg=(S*~m).sum(-1)/(C-1)
 assert np.array_equal((T*m).sum(-1).transpose(1,0,2)[::-1],np.load(f'../P947/p948c{k}.npz')['single']);gap=g['own'][:,0].astype(float);f=((abs(gap[:,::2]-gap[:,1::2])*90<=.1)&(w!=r['w'][ix,None]).reshape(len(y),16,2).all(-1))[:,None];q=(Z*m).sum(-1)<.02
 z=np.load(f'p951{k}.npz');assert str(z['code'])==sha('p951.py') and str(z['ref'])==sha(f'../P947/p948{k}.npz') and max(z['err'])<2e-5
 print('cost951',z['elapsed'],z['peak']);a=z['A'].astype(float)*100;h=z['counts'].astype(float);assert np.array_equal(a[:,:2,:16]-a[:,:2,16:32],D)
 for subset,sl in [('full',slice(2,3)),('half',slice(0,2))]:
  for mode,arr in [('AP',a),('fixed200',a*h/200)] if k else [('AP',a)]:
   L,R,U,V=np.split(arr[:,sl],4,axis=-1);p=.5*(L-R+U-V);n=.5*(L-R-U+V);d=L-R;assert np.allclose(d,p+n);mass=abs(p)+abs(n)
   def emit(key,num,den):
    B=lambda t:np.bincount(y,(f*t).sum((1,2)),minlength=C);r,b0=B(num),B(den);row=[k+1,subset,mode+'_'+key,100*r.sum()/b0.sum(),*np.percentile(100*r[sel].sum(1)/b0[sel].sum(1),[2.5,97.5])];rows.append(row);print(*row[:3],np.round(row[3:],2))
   emit('pos',abs(p),mass);emit('cancel',mass-abs(d),mass);emit('pos_net',np.sign(d)*p,abs(d))
   if subset=='half' and mode=='AP':
    for key,hyp in [('true',v),('wrong',-wrong)]:
     for part,x in [('pos',p),('neg',n)]:emit(key+'_'+part,.5*(abs(x)+hyp*x),abs(x))
with open('effects951.csv','w',newline='')as fp:csv.writer(fp).writerows(rows)

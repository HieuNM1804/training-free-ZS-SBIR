import numpy as np, hashlib,csv
from pathlib import Path as P
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[['ext','subset','metric','n','coverage','mean','lo','hi','wins','C']]
for k in (0,1):
 a=np.load(f'../P947/p948{k}.npz');b=np.load(f'p950{k}.npz');r=np.load(f'../P376/{k}.npz');g=np.load(f'../P940/p940b{k}.npz');ix=a['idx'];y=a['y'];w=a['W'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C))
 assert str(b['code'])==sha('p950.py') and str(b['ref'])==sha(f'../P947/p948{k}.npz') and all(np.array_equal(a[t],b[t])for t in ('y','idx','group','W')) and np.array_equal(ix,g['idx']) and max(b['err'])<2e-5
 print('cost',k,b['elapsed'],b['peak']); A=a['A'].astype(float)*100;D=A[:,:,1:17]-A[:,:,17:];T=b['single'][::-1,np.newaxis][:,0][:,np.searchsorted(b['ids'],w)].transpose(1,0,2,3);E=T[:,:,::2]-T[:,:,1::2];Z=T[:,:,::2]+T[:,:,1::2];m=y[:,None,None,None]==np.arange(C);S=np.sign(E);v=(S*m).sum(-1);j=np.where(m,-1,Z).argmax(-1);wrong=np.take_along_axis(S,j[...,None],-1)[...,0];avg=(S*~m).sum(-1)/(C-1)
 assert np.array_equal((T*m).sum(-1).transpose(1,0,2)[::-1],np.load(f'../P947/p948c{k}.npz')['single']);gap=g['own'][:,0].astype(float);f=((abs(gap[:,::2]-gap[:,1::2])*90<=.1)&(w!=r['w'][ix,None]).reshape(len(y),16,2).all(-1))[:,None];q=(Z*m).sum(-1)<.02
 for name,mask in [('near',np.broadcast_to(f,D.shape)),('weak',f&q)]:
  B=lambda x:np.bincount(y,(x*mask).sum((1,2)),minlength=C);u=B(abs(D))
  if not u.sum():print(k+1,name,"no measurable mass");continue
  for key,s in [('true',v),('wrong',wrong),('mean',avg),('gain_hard',v-wrong),('gain_mean',v-avg)]:
   t=B(50*D*s);base=0 if key.startswith('gain') else 50;row=[k+1,name,key,mask.sum(),u.sum()/(f*abs(D)).sum(),base+t.sum()/u.sum(),*np.percentile(base+t[sel].sum(1)/u[sel].sum(1),[2.5,97.5]),sum(t>0),C];rows.append(row);print(*row[:3],np.round(row[4:8],3))
with open('effects950.csv','w',newline='')as fp:csv.writer(fp).writerows(rows)

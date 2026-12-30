from pathlib import Path
import hashlib,numpy as np,csv
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
rows=[['Ext','cut','metric','value','lo','hi','positive_classes']]
for k,n in enumerate([25,21]):
 a=np.load(f'p911{k}.npz');b=np.load(f'p910{k}.npz');r=np.load(f'../P902/p903{k}.npz');assert str(a['src'])==sha(f'p910{k}.npz') and str(a['code'])==sha('p911.py') and max(a['err'])<2e-5
 y=r['y'];assert (np.bincount(y)==40).all();draw=np.random.default_rng(42).integers(n,size=(10000,n));z=a['Z'].reshape(len(y),2,2,13);fr=a['freq'];assert np.array_equal(z[:,0,0,10:],fr[:,0]);print('check',k,max(a['err']),sha(f'p911{k}.npz'))
 def emit(c,name,v):
  assert np.isfinite(v).all();u=np.bincount(y,weights=v)/40;row=[k+1,c,name,v.mean(),*np.percentile(u[draw].mean(1),[2.5,97.5]),(u>0).sum()];rows.append(row);print(*row[:3],*np.round(row[3:6],5))
 for i,key in enumerate(['pos_same','neg_same']):emit('all',key,100*fr[:,i,0]/fr[:,i].sum(1))
 for i,key in enumerate(['all','200']):
  d=100*(z[:,i,0,:10]-z[:,i,1,:10]);total=d.sum(1);assert abs(total-100*(b['D'][:,i,5,0]-b['D'][:,i,4,0])).max()<.002
  same=d[:,:3].sum(1);emit(key,'loss',total);emit(key,'same',same);emit(key,'other',total-same);emit(key,'diff',2*same-total);emit(key,'same_vs_same',d[:,0]);emit(key,'same_vs_opposite',d[:,1]);emit(key,'no_hits',d[:,9])
  for j,title in enumerate(['same','opposite']):
   u=z[:,i,:,3*j:3*j+3].sum(2);mass=z[:,i,:,10+j];rate=u*z[:,i,:,10:].sum(2)/mass.clip(1);emit(key,title+'_conditional_loss_change_zero_if_absent',(rate[:,0]-rate[:,1])*100)
with open('attribution.csv','w',newline='')as f:csv.writer(f).writerows(rows)

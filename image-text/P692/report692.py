from audit import *
V=np.empty((8,83,32,4));E=np.empty((83,32,3));rows=[['stratum','contrast','n','nc','mean','lo','hi','classes_up','added_hits16','added_hits200','net_pairs']]
for k in (0,1):
 z=np.load(A/f'p692{k}.npz');p=np.load(A.parent/'P690'/f'p690{k}.npz');ids=z['ids'];assert np.array_equal(ids,p['ids']) and z['err']<1e-9
 V[:,ids]=z['v'].reshape(8,-1,32,4);E[ids]=z['e'].reshape(-1,32,3);e=abs(z['v'][0,:,0]-p['v'][0,:,0,0]);print('replay',e.max(),'linear residual',z['err']);assert e.max()<1e-8
assert np.isfinite(V).all() and np.isfinite(E).all() and np.allclose(V[1],V[0,:,np.arange(32)^1,:].transpose(1,0,2))
y=np.arange(83).repeat(32);v=V.reshape(8,-1,4);en=E.reshape(-1,3);gap=100*(v[1,:,0]-v[0,:,0]);ok=[]
for group,use in [('all',gap==gap),('weak',gap>20),('strong',gap< -20),('near',abs(gap)<=5),('weaker',gap>0)]:
 print(group,use.sum(),'energy',en[use].mean(0),'APs',np.round(v[:,use,0].mean(1)*100,3))
 if group=='weak':assert use.sum()==504
 for tag,i,j in [('companion',1,0),('own',2,0),('complement',5,0),('same',2,3),('foreign',2,4),('same_matched',2,6),('foreign_matched',2,7),('energy_same',0,1),('energy_foreign',0,2)]:
  energy=tag.startswith('energy');d=(en[use,i]-en[use,j]) if energy else (v[i,use,0]-v[j,use,0]);r=ci(100*d,y[use]);rows.append([group,tag,use.sum(),r[4],*r[:4],*(['']*3 if energy else (v[i,use,1:]-v[j,use,1:]).sum(0))]);
  if group=='weak':
   print(tag,np.round(r[:3],4),r[3]);
   if tag not in ['companion','complement']:ok.append(r[1]>0 and (tag!='own' or r[0]>=1.5))
print('gate',ok);table(A/'results692.csv',rows)

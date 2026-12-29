from audit import *
V=np.empty((2,6,83,32,4));base=np.empty((83,32));rows=[['stratum','space','contrast','n','mean_pp','lo','hi','classes_up','classes','gross_gain','gross_loss']]
for k in (0,1):
 z=np.load(A/f'p693{k}.npz');p=np.load(A/f'p692{k}.npz');ids=z['ids'];v=z['v'];assert np.array_equal(ids,p['ids']) and max(z['err'])<1e-10
 err=abs(v[:,3,:,0]-p['v'][[2,5],:,0]);print('replay',err.max(),err.mean(),z['err']);assert err.max()<1e-8 and np.array_equal(v[0,0],p['v'][0]);V[:,:,ids]=v.reshape(2,6,len(ids),32,4);base[ids]=p['v'][0,:,0].reshape(-1,32)
assert np.isfinite(V).all();gap=(base[:,np.arange(32)^1]-base).flatten()*100;y=np.arange(83).repeat(32)
for g,u in [('all',gap==gap),('weak',gap>20),('strong',gap< -20),('near',abs(gap)<=5)]:
 if g=='weak':assert u.sum()==504
 for i,space in enumerate(['span','complement']):
  a,b,c,d,e,f=V[i,:,:,:,0].reshape(6,-1)[:,u]*100;supply=(c-a+d-b)/2;remove=(b-a+d-c)/2;assert np.allclose(supply+remove,d-a)
  for label,t in [('remove_alone',b-a),('supply_alone',c-a),('remove',remove),('supply',supply),('supply-remove',c-b),('paired-other',d-e),('paired-foreign',d-f),('both',d-a)]:
   r=[g,space,label,int(u.sum()),*ci(t,y[u])];rows.append(r)
   if g in ('all','weak'):print(*r[:3],np.round(r[4:7],4))
table(A/'results693.csv',rows)

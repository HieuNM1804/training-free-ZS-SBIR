from audit import *
V=np.empty((6,83,32,3,7));rows=[['support','contrast','delta','lo','hi','classes_up','classes','gross_up','gross_down','net_pairs','delta_H16','delta_H200','top16','17-200','tail']]
for k in (0,1):
 z=np.load(A/f'p690{k}.npz');p=np.load(A.parent/'P575'/f'd600{k}.npz');ids=z['ids'];v=z['v'].reshape(6,len(ids),32,3,7);assert np.array_equal(p['ids'],ids) and max(z['e'])<1e-8 and np.array_equal(v[0],v[3]);V[:,ids]=v
 err=abs(v[0,:,:,0,0]-p['ap'][:,:,:,1].reshape(len(ids),32));print('replay',err.mean(),err.max(),'BC',z['e']);assert err.mean()<.0002
assert np.isfinite(V).all();y=np.arange(83).repeat(32);g=[]
for j,key in enumerate(['all','other','common']):
 a,b,c,_,d,e=V[:,:,:,j,:].reshape(6,-1,7);print(key,'AP',np.round(V[:,:,:,j,0].mean((1,2))*100,5))
 for name,x in [('ind-DD',b-a),('same-DD',c-a),('same-ind',c-b),('swap',e-d),('interaction',(c-b)-(e-d))]:
  assert abs(x[:,0]-x[:,4:].sum(1)).max()<1.e-9
  r=[key,name,*ci(x[:,0]*100,y),*x[:,1:4].sum(0),*x[:,4:].mean(0)*100];rows.append(r)
  if name in ['same-ind','interaction']:print(name,np.round(r[2:5],5),r[5],np.round(r[9:],4))
  if j<2 and name=='same-ind':g.append(r[2]>=1.5 and r[3]>0)
  if j==2 and name=='interaction':g.append(r[3]>0)
print('gate',g);table(A/'results690.csv',rows)

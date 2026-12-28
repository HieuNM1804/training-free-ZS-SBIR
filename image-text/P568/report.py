from audit import *
rows=[['ext','measure','macro','lo','hi','positive_classes','classes','gain','loss']]
for k in [0,1]:
 z=np.load(A/f'terms{k}.npz');p=np.load(A.parent/f'P567/terms{k}.npz');y=z['q'];v=z['p'];assert np.array_equal(p['y'],y) and np.array_equal(np.unique(y),np.unique(v))
 assert len(y)==[14179,12694][k] and len(v)==[17100,12552][k]
 delta=abs(z['row'].T-p['x'][:,[0,5,4]]);assert delta.max()<1.e-5 and delta.max()==z['check'];print('drift',delta.max())
 c=np.unique(y)
 def avg(a,l):
  assert a.shape==(3,len(l)) and np.isfinite(a).all();return np.stack([a[:,l==j].mean(1,dtype=float)*100 for j in c],axis=1)
 b,q,p=avg(z['row'],y);r,u,w=avg(z['col'],v)
 for tag,x in [('forward_sketch',q-b),('forward_photo',p-b),('reverse_sketch',u-r),('reverse_photo',w-r),('forward_query_minus_candidate',q-p),('reverse_query_minus_candidate',w-u),('role',((q-p)+(w-u))/2),('domain',((q-p)+(u-w))/2)]:
  out=ci(x,c);rows.append([k+1,tag,*out]);print(k+1,tag,np.round(out[:3],4),out[3:5])
table(A/'effects.csv',rows)

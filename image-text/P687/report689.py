from audit import *
rows=[['ext','matching','n_pairs','coverage','matched_classes','cut','arm','delta','lo','hi','wins','classes','up','down']];g=[]
for k in (0,1):
 z=np.load(A/f'p689{k}.npz');p=np.load(A/'p687{}.npz'.format(k));d=np.load(A/'p688{}.npz'.format(k))['d'];y=z['y'];v=z['v'];m=z['m'];err=np.max(abs(v[:,:,0]-p['v']));assert err<2.e-5 and np.array_equal(d,z['d']) and np.isfinite(v).all() and np.array_equal(y,p['y']) and np.array_equal(z['idx'],p['idx']);print('replay',err)
 for h,label in enumerate(['DD','both']):
  a,b,c=m[3*h:3*h+3];n=a.sum();nc=len(np.unique(z['labs'][a]));assert (a==c*d).all() and (b==c*~d).all() and np.array_equal(np.sort(z['labs'][a]),np.sort(z['labs'][b]));print(k+1,label,n,nc,n/d.sum(),'imbalance',np.round(z['conf'][a].mean(0)-z['conf'][b].mean(0),4))
  for i,arm in enumerate(['order','spectrum','FP'],1):
   for j,cut in enumerate(['all','200']):
    # subtraction of the two order-averaged increments reduces to the difference between single interventions
    r=[k+1,label,n,n/d.sum(),nc,cut,arm,*ci(100*(v[i,:,1+h*3,j]-v[i,:,2+h*3,j]),y)];rows.append(r)
    if j:print(arm,np.round(r[7:10],5))
    if j and i==2:g.append(n/d.sum()>=0.15 and nc>=15 and r[9]<0)
print('gate',g);table(A/'results689.csv',rows)

from audit import *
rows=[['ext','control','delta','lo','hi','wins','classes','gain','loss']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');old=np.load(A.parent/f'P392/{k}.npz');a=z['scores'][:,k].astype(float)*100;y=z['y'];assert np.array_equal(y,old['y']) and np.array_equal(z['scores'][:,:,:1],old['scores'][:,:,:1]) and np.array_equal(z['hit'][:,:1],old['hit'][:,:1]);print(k+1,'max logit std error',z['diag'][:,4].max());assert z['diag'][:,4].max()<2e-6
 for label,b in [('perm',a[:,2]),('gauss',a[:,3]),('opposite',a[:,4]),('symmetric',(a[:,3]+a[:,4])/2)]:
  v=ci(a[:,1]-b,y);rows.append([k+1,label,*v]);print(k+1,label,np.round(v[:3],5))
table(A/'paired.csv',rows)

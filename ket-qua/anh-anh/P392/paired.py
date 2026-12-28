from audit import *
rows=[['ext','control','delta','lo','hi','wins','classes','gain','loss']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');old=np.load(A.parent/f'P391/{k}.npz');a=z['scores'][:,k].astype(float)*100;y=z['y'];assert np.array_equal(y,old['y']) and np.array_equal(z['scores'][:,:,:2],old['scores'][:,:,:2]) and np.array_equal(z['hit'][:,:2],old['hit'][:,:2]);print(k+1,'max angle cosine drift',z['diag'][:,1].max());assert z['diag'][:,1].max()<1e-6
 for label,b in [('perm',a[:,2]),('gauss',a[:,3]),('opposite',a[:,4]),('symmetric',(a[:,3]+a[:,4])/2)]:
  v=ci(a[:,1]-b,y);rows.append([k+1,label,*v]);print(k+1,label,np.round(v[:3],5))
table(A/'paired.csv',rows)

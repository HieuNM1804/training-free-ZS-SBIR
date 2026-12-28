from audit import *
rows=[['ext','factor','delta','lo','hi','wins','classes','gain','loss','share']]
for k in (0,1):
 a=np.load(A/f'terms{k}.npz');b=np.load(A.parent/f'P499/terms{k}.npz');assert all(np.array_equal(a[j],b[j]) for j in ['idx','qsha','psha','y']);assert np.array_equal(a['scores'][:,:,[0,3]],b['scores'][:,:,[0,3]])
 y=a['y'];s=a['scores'][:,k].astype(float)*100;d=s[:,3]-s[:,0];print('logits',k+1,a['summ'].mean(0))
 for tag,i,j in [('mean',1,2),('order',4,5)]:
  effect=(s[:,i]-s[:,j]+d)/2
  for role,col in [(tag,effect),('content'if i==1 else 'spectrum',d-effect)]:
   row=[k+1,role,*ci(col,y),col.mean()/d.mean()];print(role,np.round(row[2:5],4),round(row[-1],4));rows.append(row)
table(A/'effect.csv',rows)

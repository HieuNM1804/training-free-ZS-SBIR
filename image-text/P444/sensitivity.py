from audit import *
rows=[['split','role','sample','n','core','repaired','broken','benefit_in_core','delta','lo','hi','total']]
for k in range(2):
 z=np.load(A/f'{k}.npz');b=np.load(A.parent/f'P442/{k}.npz');h=np.load(A.parent/f'P301/{k}.npz');y=z['y'];a=z['ap'].astype(float)*100;s=z['above'];core=np.diff(b['ptr'])>0;diff=(z['ids']!=h['h'][:,:2]).any(1)
 print('different',np.where(diff)[0],z['ids'][diff],h['h'][diff,:2],core[diff]);assert np.array_equal(b['y'],y)
 for name,m in [('all',y>=0),('identical',~diff)]:
  for role,j in [('first',1),('second',2),('ceiling',None)]:
   pick=a[:,:3].argmax(1) if j is None else np.full(len(a),j);u=np.arange(len(a));out=a[u,pick];bad=s[u,pick]>0;d=out-a[:,0];ok=(s[:,0]==0);r=[k+1,role,name,int(m.sum()),int((core&m&~bad).sum()),int((~ok&m&~bad).sum()),int((ok&m&bad).sum()),d[m&core].mean(),*ci(d[m],y[m])[:3],out[m].mean()];print(*r[:7],np.round(r[7:],6));rows.append(r)
table(A/'sensitivity.csv',rows)

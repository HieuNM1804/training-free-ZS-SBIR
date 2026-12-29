from audit import *
from scipy.stats import spearmanr
rows=[['ext','arm','ref','mAP','delta','lo','hi','wins','classes','up','down','P200','hit1']];cl=[['split','class','arm','mAP']];names=['DD','correction','sham_matched','permuted','reverse']
for k in [0,1]:
 z=np.load(A/f'd597{k}.npz');y=z['y'];v=z['scores'].astype(float)*100;D=z['diagnostic'];ref=np.load(A/f'd575{k}.npz')
 assert all(np.array_equal(ref[l],z[l]) for l in ('y','idx','psha','qsha','ref')) and abs(v[:,0,0]-100*ref['scores'][:,0,0]).mean()<.01 and max(z['checks'])<2.e-5
 assert np.isfinite(D).all() and D.shape==(4,32875)
 print('spearman cross half, sham',spearmanr(*D[:2]).statistic,spearmanr(*D[2:]).statistic,'quantiles',np.quantile(D[2],[0,.5,.9,.99,1]))
 for j,name in enumerate(names):
  for i in np.unique(y):cl.append([k+1,i,name,v[y==i,0,j].mean()])
  for i in [0]+([2,3,4]if j==1 else []):
   row=[k+1,name,names[i],v[:,0,j].mean(),*ci(v[:,0,j]-v[:,0,i],y),*v[:,1:,j].mean(0)];rows.append(row);print(*row[:3],np.round(row[3:8],3),round(row[-2],3))
table(A/'d597.csv',rows);table(A/'d597-classes.csv',cl)

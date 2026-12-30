import numpy as np,csv
rows=[]
for i in (1,2):
 v=np.load(f'diag{i}.npz')['v'];print(i,v.shape);c=v.shape[1];assert v.shape==(4,c,c-1,11);w=np.random.default_rng(42).multinomial(c,np.ones(c)/c,10000)
 for name,x in zip(('CLIP','FP','AR','P376'),v):
  y=x.mean(1);z=y[:,0]-y[:,5];r=[i,name,*y.mean(0),z.mean(),*np.quantile(w@z/c,[.025,.975])];rows.append(r);print(name,np.round(r[2:],3))
with open('summary.csv','w',newline='')as f:
 cw=csv.writer(f);cw.writerow('split model wrong wrong_good both_wrong sum_positive both_correct subtract add sign_repro sign_match fixed damaged gain lo hi'.split());cw.writerows(rows)

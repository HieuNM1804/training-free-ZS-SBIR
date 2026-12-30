from pathlib import Path as P
import numpy as np,hashlib,csv
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[]
for k,C in enumerate((25,21)):
 z=np.load(f'p1049{k}.npz');assert str(z['code'])==sha('p1049.py');idx,y,a,u,r,g,m,b,first=z['out'].T;y=y.astype(int);t=np.load(f'../P1028/p1028{k}.npz');assert np.array_equal(y,t['y']) and np.max(abs(a-t['out'][:,3]))<1e-5
 assert np.array_equal(idx,np.arange(len(y))) and np.all(u+1e-8>=a) and np.all(u+1e-8>=r) and np.all(u+1e-8>=g) and np.all(u<=1+1e-8)
 I=np.random.default_rng(42).integers(C,size=(10000,C));D=np.bincount(y)[I].sum(1);print('Ext',k+1,'timing',z['elapsed'],'n',len(y))
 for name,x in [('P376',a),('best',u),('random',r),('first',g),('best_gain',u-a),('best_minus_random',u-r),('first_minus_random',g-r),('first_gain',g-a),('moved',m),('gain_above_10',u-a>.1)]:
  v=np.bincount(y,100*x);ci=np.percentile(v[I].sum(1)/D,[2.5,97.5]);rows.append([k+1,name,len(x),100*x.mean(),*ci]);print(name,np.round(rows[-1][-3:],5))
with open('effects1049.csv','w',newline='')as f:
 w=csv.writer(f);w.writerow('split name nq estimate lo hi'.split());w.writerows(rows)

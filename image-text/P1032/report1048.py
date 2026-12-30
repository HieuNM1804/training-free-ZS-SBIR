from pathlib import Path as P
import numpy as np,hashlib,csv
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[]
for k,C in enumerate((25,21)):
 z=np.load(f'p1048{k}.npz');assert str(z['code'])==sha('p1048.py');i,y,a,u,v,n,h,m=z['out'].T;y=y.astype(int);t=np.load(f'../P1028/p1028{k}.npz');assert np.array_equal(y,t['y']) and np.max(abs(a-t['out'][:,3]))<1e-5
 assert np.all(u+1e-8>=a) and np.all(v+1e-8>=u) and np.all(v<=1+1e-8)
 I=np.random.default_rng(42).integers(C,size=(10000,C));D=np.bincount(y)[I].sum(1);print('Ext',k+1,'timing',z['elapsed'],'n',len(y),'pairs',n.sum(),'matched',sum(n>0),'inversions',h.sum(),sum(h>0))
 for name,x in [('P376',a),('pair',u),('endpoint',v),('only_pair_gain',u-a),('endpoint_gain',v-a),('support',(n>0).astype(float)),('any_wrong',(h>0).astype(float)),('all_matched_queries_perfect',np.where(n>0,1.,a))]:
  r=np.bincount(y,100*x);ci=np.percentile(r[I].sum(1)/D,[2.5,97.5]);rows.append([k+1,name,len(x),100*x.mean(),*ci]);print(name,np.round(rows[-1][-3:],6))
with open('effects1048.csv','w',newline='')as f:
 w=csv.writer(f);w.writerow('split name nq estimate lo hi'.split());w.writerows(rows)

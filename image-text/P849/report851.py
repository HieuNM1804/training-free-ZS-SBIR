from pathlib import Path
import numpy as np,csv,hashlib,json
rows=[['split','name','n','token','delta_all','delta_200','gain','loss','balance','balance_without','delta_200_without']]
for k in range(2):
 f=np.load(f'p850{k}.npz');y=f['y'].repeat(2);r=np.load(f'../P376/{k}.npz');ix=f['ids'].ravel();p=np.load(f'../P805/p805{k}.npz');names=p['classes'].tolist();assert np.array_equal(y,r['y'][ix]);assert names==sorted(names) and len(names)==max(y)+1
 a,b=[100*np.diff(f[j][:,1:3].astype(float),axis=1).ravel() for j in (['cross','ap'] if k else ['ap','cross'])];g=f['detail'][:,2,2:];net=g[:,0]-g[:,1];print(k,'total',net.sum());w=r['w'][ix]
 for c in np.unique(y):
  m=y==c;assert m.sum()==40 and np.unique(w[m]).size==1;rows.append([k+1,names[c],int(m.sum()),int(w[m][0]),a[m].mean(),b[m].mean(),*g[m].sum(0),net[m].sum(),net[~m].sum(),b[~m].mean()])
 rr=[i for i in rows[1:] if i[0]==k+1];print('worst',sorted(rr,key=lambda x:x[8])[:3]);print('without range',[(min(i[j]for i in rr),max(i[j]for i in rr))for j in (9,10)])
with open('byclass851.csv','w',newline='')as g:csv.writer(g).writerows(rows)

from pathlib import Path
import numpy as np,csv,hashlib,json
R=[['split','name','count','mean','low','high']]
for k in range(2):
 p=np.load(f'../P376/{k}.npz');a=np.load(f'p825{k}.npz');n=[25,21][k];N=[14179,12694][k];y=p['y'];v=p['scores'][:,k].astype(float)*100;assert v.shape==(N,4) and np.isfinite(v).all() and np.allclose(v.mean(0)[[0,2]],[[76.251190,76.442223],[74.526757,75.321896]][k],atol=1e-5);z=a['ids'].ravel();idx=np.random.default_rng(42).integers(n,size=(10000,n));hit=(p['ranks']>0)&(p['ranks']<=32);b=a['detail'];assert np.array_equal(y[z],a['y'].repeat(2)) and np.array_equal(hit[z,2],b[:,6]) and np.array_equal(p['w'][z],b[:,4]);m=b[:,5]==1
 def report(s,x,l):
  t=np.bincount(l,weights=x,minlength=n);d=np.bincount(l,minlength=n)[idx].sum(1);w=t[idx].sum(1);r=[k+1,s,len(x),x.mean(),*np.percentile(w[d>0]/d[d>0],[2.5,97.5])];print(*r[:3],np.round(r[3:],5));R.append(r)
 for j,s in enumerate(['DD','CLS','P376','fixed50']):report(s,v[:,j],y)
 for s,x in [('oracle',v.max(1)),('delta',v.max(1)-v[:,2]),('oracle2',v[:,[0,2]].max(1))]:report(s,x,y)
 for s,x in [('any',hit.any(1)),('DD',hit[:,0]),('CLS',hit[:,1]),('fixed50',hit[:,3])]:report('recall_'+s,100*x[z][m],y[z][m])
 report('gain_missing',v[z][m].max(1)-v[z][m,2],y[z][m]);print('max gain contrib',sum(v[z][m].max(1)-v[z][m,2])/len(z));print('metadata',p['gallery'],p['psha'],p['gridsha'])
with open('oracle828.csv','w',newline='')as f:csv.writer(f).writerows(R)

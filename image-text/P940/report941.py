from pathlib import Path as P
import numpy as np,hashlib,csv,json
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['ext','metric','mean','lo','hi','wins','n']]
for k in [0,1]:
 a,b,c=[np.load(f'../P{base}/p{n}{k}.npz')for base,n in [(933,936),(937,937),(937,938)]];d=np.load(f'../P865/p865b{k}.npz');y=a['y'];idx=a['idx'];C=len(set(y));draw=np.random.default_rng(42).integers(C,size=(10000,C));assert all(np.array_equal(t['idx'],idx) and np.array_equal(t['y'],y) for t in [b,c]) and np.array_equal(d['y'][idx],y)
 X=np.column_stack([a['A'][:,0,7:],b['A'][:,0,7:],c['A'][:,0,6:]]).astype(float)*100;ap=a['A'][:,0,:].astype(float)*100;dd=ap[:,5];v=ap[:,3];s=np.maximum(dd,v);u=X.max(1);ref=d['ap'][idx].max(1)*100;hard=ref<50;assert X.shape[1]==8
 def emit(metric,x):
  t=np.bincount(y,x);n=np.bincount(y);row=[k+1,metric,x.mean(),*np.percentile(t[draw].sum(1)/n[draw].sum(1),[2.5,97.5]),sum(t>0),len(y)];rows.append(row);print(*row[:2],np.round(row[2:5],3))
 emit('DD',dd);emit('P376',v);emit('best2',s);emit('best8',u);emit('best10',np.maximum(u,s));emit('increment8',np.maximum(0,u-s));emit('hard_increment8',np.maximum(0,u-s)*hard);emit('hard_increment_over12',np.maximum(u-ref,0)*hard);emit('hard_all_lost',(100-s)*hard);emit('best20',np.maximum(ref,u));print('hard',hard.sum(),'wins:',(u>s).sum(),(u[hard]>s[hard]).sum(),(u[hard]>ref[hard]).sum())
with open('bounds941.csv','w',newline='') as fp:csv.writer(fp).writerows(rows)

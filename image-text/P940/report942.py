from pathlib import Path as P
import numpy as np,hashlib,csv,json
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['ext','metric','mean','lo','hi','wins','n']]
for k in [0,1]:
 a,b,c=[np.load(f'../P{base}/p{n}{k}.npz')for base,n in [(933,936),(937,937),(937,938)]];d=np.load(f'../P865/p865b{k}.npz');y=a['y'];idx=a['idx'];C=len(set(y));draw=np.random.default_rng(42).integers(C,size=(10000,C));assert all(np.array_equal(t['idx'],idx) and np.array_equal(t['y'],y) for t in [b,c]) and np.array_equal(d['y'][idx],y)
 X=np.column_stack([a['A'][:,0,7:],b['A'][:,0,7:],c['A'][:,0,6:]]).astype(float)*100;ap=a['A'][:,0,:].astype(float)*100;dd=ap[:,5];v=ap[:,3];s=np.maximum(dd,v);u=X.max(1);ref=d['ap'][idx].max(1)*100;hard=ref<50;assert X.shape[1]==8
 def emit(metric,x):
  t=np.bincount(y,x);n=np.bincount(y);row=[k+1,metric,x.mean(),*np.percentile(t[draw].sum(1)/n[draw].sum(1),[2.5,97.5]),sum(t>0),len(y)];rows.append(row);print(*row[:2],np.round(row[2:5],3))
 assert str(c['ref'])==sha(f'../P937/p937{k}.npz') and str(b['ref'])==sha(f'../P933/p936{k}.npz')
 for src,lab in zip((a,b,c),('933/p936','937/p937','937/p938')):
  assert str(src['code'])==sha(f'../P{lab}.py') and max(src['err'])<2e-5
 G=X.reshape(len(y),4,2)-s[:,None,None];I=np.arange(len(y));results=[]
 for h in range(2):
  chosen=G[:,:,h].argmax(1);mask=G[I,chosen,h]>0;val=G[I,chosen,1-h]*mask;swap=G[I,chosen^2,1-h]*mask;uniform=G[:,:,1-h].mean(1)*mask
  results.append([G[I,chosen,h]*mask,val,swap,uniform]);print('direction',h,mask.sum(),(val>0).sum(),(val<0).sum(),(val==0).sum()-(~mask).sum());emit('transfer_'+str(h),val)
 disc,fwd,swap,rnd=np.mean(results,0);joint=np.maximum(G.min(2).max(1),0);both=(joint>0);print('joint',both.sum(),'hard',sum(hard&both),'of',sum(hard))
 for name,v0 in [('discovery',disc),('transfer',fwd),('destination_swap',swap),('uniform',rnd),('vs_swap',fwd-swap),('vs_uniform',fwd-rnd),('min_oracle',joint)]:
  emit(name,v0);emit('hard_'+name,v0*hard)
 np.savez_compressed(f'paired942{k}.npz',y=y,idx=idx,G=G,hard=hard,baseline=s,details=results)
with open('transfer942.csv','w',newline='') as fp:csv.writer(fp).writerows(rows)

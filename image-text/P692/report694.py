from audit import *
V=np.zeros((2,83,32,6));base=np.zeros((83,32));rows=[['stratum','eps','contrast','n_pairs','classes','APpp','low','high','classes_positive']]
for k in range(2):
 z=np.load(A/f'p694{k}.npz');p=np.load(A/f'p692{k}.npz');ids=z['ids'];assert np.array_equal(ids,p['ids']) and max(z['err'])<1e-9
 V[:,ids]=z['v'].reshape(2,len(ids),32,6);base[ids]=p['v'][0,:,0].reshape(-1,32);print('reconstruction',max(z['err']))
assert np.isfinite(V).all();gap=(base[:,np.arange(32)^1]-base)*100;assert (gap>20).sum()==504
b=np.random.default_rng(42).integers(83,size=(10000,83));ok=[]
for group,mask in [('all',gap==gap),('weak',gap>20)]:
 for eps,w in zip([.1,.05],V):
  n,a,c,d,e,f=(w*mask[:,:,None]).sum(1).T;den=n[b].sum(1);assert den.min()>0
  for label,x in [('own',a),('DD',f),('other',c),('foreign',d),('random',e),('own-DD',a-f),('own-other',a-c),('own-foreign',a-d),('own-random',a-e)]:
   r=[group,eps,label,n.sum(),(n>0).sum(),100*x.sum()/n.sum(),*np.percentile(100*x[b].sum(1)/den,[2.5,97.5]),(x>0).sum()];rows.append(r)
   if label in ['own','own-foreign','own-random'] and group=='all':ok.append(r[6]>0 if eps==.1 else r[5]>0)
   if group=='all' or eps==.1:print(group,eps,label,int(n.sum()),np.round(r[5:8],4),r[8])
print('gate',ok);table(A/'results694.csv',rows)

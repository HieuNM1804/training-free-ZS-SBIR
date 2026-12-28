from audit import *
p=A.parent;out=[['ext','n_changed','positions','sets','group','n','delta','lo','hi']]
for k in range(2):
 m,y,_=read(p/f'P350/residual350a/{k}');j=m['indices'];z=np.load(A/f'{k}.npz');b=np.load(p/f'P376/{k}.npz');f=np.load(p/f'P302/{k}.npz');ids=z['h'];orig=np.load(p/f'P301/{k}.npz')['h'][j];different=(ids!=orig).any(1);miss=(np.sort(ids)!=np.sort(orig)).any(1);hard=(b['ranks'][j]>32).all(1)
 print(k,'rows',np.flatnonzero(different),'set',sum(miss),'pos',np.where(ids!=orig)[1]);assert np.array_equal(f['y'][j],y)
 a=f['ap'][:,ids,y[:,None]].astype(float).mean(0);d=a[:,::2]-a[:,1::2];weight=np.abs(d).sum(1);assert (weight>0).all();v=(50*(np.sign(z['margin'][:,0])-1)*d).sum(1)/weight
 for role,ok in [('all',~different),('miss',hard&~different)]:
  row=[k+1,different.sum(),(ids!=orig).sum(),miss.sum(),role,ok.sum(),*ci(v[ok],y[ok])[:3]];print(row);out.append(row)
 print('P435 ids',z['rel'])
table(A/'sensitivity.csv',out)

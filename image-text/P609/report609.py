from audit import *
rows=[['ext','cut','seed','mAP','nq','nohit','eligible','fraction_loss','same','other','diff','lo','hi','classes_neg','classes']]
cls=[['ext','cut','class','n','nohit','weight','same_weighted','other_weighted']]
for k,n in enumerate([14179,12694]):
 z=np.load(A/f'assess609v{k}.npz');ref=np.load(A.parent/f'P376/{k}.npz');s=np.load(A.parent/f'P291/source{k}.npz');m=np.load(A/f'score609{k}.npz')
 y=z['y'];src=z['src'];v=z['rows'].astype('f8');assert v.shape==(n,2,7) and np.isfinite(v).all() and np.array_equal(src,s['src']) and np.array_equal(y,ref['y']) and np.array_equal(y,s['y'])
 assert m['nq']==n and m['psha']==ref['psha'] and str(m['qsha'])==json.loads((A.parent/'P376/checks.json').read_text())[k]['qsha']
 er=abs(100*(v[:,k,0]-ref['scores'][:,k,0]));print('AP abs drift mean and max',er.mean(),er.max());assert er.mean()<.01
 c=len(np.unique(y));B=np.random.default_rng(42).integers(c,size=(10000,c));count=np.bincount(src)[src]
 for h,cut in enumerate(['all','200']):
  ap,hits,w,a,b,u,t=v[:,h].T;assert (w>=0).all() and (w<=1-ap+1.e-6).all();w=w*(count>1);C=lambda x:np.bincount(y,x,minlength=c);W=C(w);assert W.min()>0
  for seed,q,r in [(42,a,b),(2026,u,t),('pooled',(a+u)/2,(b+t)/2)]:
   q1=C(q*w);q2=C(r*w);d=q1-q2;ci95=np.percentile(100*d[B].sum(1)/W[B].sum(1),[2.5,97.5]);row=[k+1,cut,seed,100*ap.mean(),n,sum(hits==0),sum(w>0),w.sum()/(1-ap).sum(),100*q1.sum()/w.sum(),100*q2.sum()/w.sum(),100*d.sum()/w.sum(),*ci95,sum(d<0),c];rows.append(row);print(*row[:3],np.round(row[3:],4))
  for j in range(c):cls.append([k+1,cut,j,sum(y==j),sum((y==j)&(hits==0)),W[j],q1[j],q2[j]])
table(A/'effects.csv',rows);table(A/'classes.csv',cls)

from audit import *
rows=[['ext','n','fraction_loss','fraction_partners','gap_abs','gap_mean','same','other','delta','lo','hi','classes_negative']]
for k in [0,1]:
 a=np.load(A/f'ap611{k}.npz');z=np.load(A/f'assess609v{k}.npz');y=z['y'];n,m,b,d,u,v=a['data'].astype(float).T
 assert np.array_equal(y,a['y']) and np.all(n<=m) and u.max()<.010001 and (m==np.bincount(z['src'])[z['src']]-1).all()
 w=z['rows'][:,0,2].astype(float);ok=n>0;h=w*ok;c=len(np.unique(y));B=np.random.default_rng(42).integers(c,size=(10000,c));C=lambda x:np.bincount(y,x*h,minlength=c);W=C(1);D=C(b-d);assert W.min()>0
 pct=lambda x:100*C(x).sum()/W.sum();lo,hi=np.percentile(100*D[B].sum(1)/W[B].sum(1),[2.5,97.5])
 row=[k+1,int(ok.sum()),h.sum()/w.sum(),n.sum()/m.sum(),*map(pct,[u,v,b,d,b-d]),lo,hi,(D<0).sum()];rows.append(row);print(k+1,np.round(row,5))
table(A/'paired611.csv',rows)

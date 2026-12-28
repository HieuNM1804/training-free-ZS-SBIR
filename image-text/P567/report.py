from audit import *
rows=[['ext','variant','n','mAP','change','low','high','positive_classes','classes','gain','loss','abs_mean']]
for k in (0,1):
 z=np.load(A/f'terms{k}.npz');r=np.load(A.parent/f'P566/terms{k}.npz');y=z['y'];x=z['x'].astype(float)*100
 assert all(np.array_equal(z[j],r[j]) for j in ['y','psha','qsha']) and np.array_equal(z['x'][:,:3],r['x'][:,:3]);print('split',k+1,'check',z['check'])
 assert x.shape==([14179,12694][k],6) and np.isfinite(x).all() and (x>=0).all() and (x<=100.001).all() and max(z['check'])<2e-5
 b,q,p,m,n,u=x.T
 def row(name,d,ap=None):
  stat=ci(d,y);rows.append([k+1,name,len(y),ap.mean() if ap is not None else '',*stat,abs(d).mean()]);print(name,round(ap.mean(),4) if ap is not None else '--',np.round(stat[:3],5),stat[3:5])
 for name,a in zip(['DD','cap_query','cap_photo','mass_only','normalized_photo','normalized_query'],x.T):row(name,a-b,a)
 row('mass_given_cap',p-n);row('shape_given_mass',p-m);row('AP_interaction',p-m-n+b);row('normalized_gap_query_minus_photo',u-n);row('query_rounding',u-q)
table(A/'effects.csv',rows)

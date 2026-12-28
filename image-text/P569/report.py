from audit import *
rows=[['ext','cut','contrast','estimate','lo','hi','positive','classes','gross_plus','gross_minus']]
for k in (0,1):
 a=np.load(A.parent/f'P568/terms{k}.npz');b=np.load(A/f'terms{k}.npz');assert all(np.array_equal(a[key],b[key])for key in ('p','q'))
 c=np.unique(a['q']);assert np.array_equal(c,np.unique(a['p'])) and b['check']<1e-5
 def agg(x,y):
  assert np.isfinite(x).all() and x.shape==(3,len(y));return np.stack([100*x[:,y==i].mean(1,dtype=float) for i in c],axis=1)
 def measures(z):
  u,q,p=agg(z['row'],z['q']);v,s,h=agg(z['col'],z['p']);f=q-p;r=h-s
  return dict(forward=f,reverse=r,role=(f+r)/2,domain=(f-r)/2,forward_sketch=q-u,forward_photo=p-u,reverse_sketch=s-v,reverse_photo=h-v)
 all_,cut=(measures(a),measures(b)) if k==0 else (measures(b),measures(a))
 for tag,v in [('all',all_),('200',cut),('200-all',{key:cut[key]-all_[key]for key in all_})]:
  for name,x in v.items():
   stat=ci(x,c);rows.append([k+1,tag,name,*stat]);
   if name in ['forward','reverse','domain','role']:print(k+1,tag,name,np.round(stat[:3],4))
table(A/'effects.csv',rows)

from audit import *
rows=[['split','cell','n','dd','axis','change','name','L','H','others','l','h','interaction','ilo','ihi','excess','elo','ehi','rho_class']]
for k in range(2):
 z=np.load(A/f'{k}.npz');v=np.load(A.parent/f'P330/{k}.npz');r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];gt=np.load(A.parent/f'P301/{k}.npz')['gt'].astype('f8')*100
 y=z['y'];w=z['label'];assert np.array_equal(y,v['y']) and np.array_equal(z['ap'][:2],v['ap'][:2])
 a,b,c,d=z['ap'].astype('f8')*100;h=(v['h'][1].astype('i4')==w[:,None]).any(-1);n=(c-a+b-d)/2;o=(d-a+b-c)/2;j=b-c-d+a;assert np.allclose(n+o,b-a) and (n[w<0]==0).all()
 for tag,g in [('all',r!=0),('covered',w>=0),('missing',w<0),('in32',(r>0)&(r<=32)),('deep',r>512),('deep_out',(r>512)&~h)]:
  if tag=='all':g=y>=0
  corr=''
  if tag not in ['all','missing']:
   vals=np.array([[val[g&(y==i)].mean() for val in [n,gt]] for i in np.unique(y[g])]);corr=np.corrcoef(vals.T)[0,1]
  stat=lambda x:ci(x[g],y[g])[:3];row=[k+1,tag,g.sum(),a[g].mean(),b[g].mean(),(b-a)[g].mean(),*stat(n),*stat(o),*stat(j),*stat(n-(b-a)/2),corr];rows.append(row);print(*[round(t,3) if isinstance(t,float) else t for t in row])
table(A/'odds.csv',rows)

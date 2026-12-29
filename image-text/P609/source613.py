from audit import *
rows=[['ext','mode','sources','same','other','difference_pp','lo','hi','negative_classes','negative_sources','median_source_delta']]
per=[['ext','src','class','n','mass','same','other']]
for k in (0,1):
 z=np.load(A/f'assess609v{k}.npz');a=np.load(A/f'ap611{k}.npz');v=z['rows'].astype('f8');y=z['y'];i=z['src'];n,m,b,d,u,t=a['data'].astype('f8').T
 assert np.array_equal(y,a['y']) and np.all(n<=m) and u.max()<=.010001
 ok=n>0;w=ok*v[:,0,2];idx,first=np.unique(i[w>0],return_index=True);yy=y[w>0][first];assert len(set(zip(i,y)))==len(set(i))
 for name,W in [('loss_in_source',w),('equal_sketch_in_source',ok.astype(float))]:
  sums=lambda x:np.bincount(i,W*x)[idx];den=sums(1);assert den.min()>0
  l=100*sums(b)/den;r=100*sums(d)/den;diff=l-r
  rows.append([k+1,name,len(idx),l.mean(),r.mean(),*ci(diff,yy)[:3],int((np.bincount(yy,diff)<0).sum()),int((diff<0).sum()),np.median(diff)])
  if name=='loss_in_source':per.extend([[k+1,*z]for z in zip(idx,yy,np.bincount(i[w>0])[idx],den,l,r)])
  print(*rows[-1][:3],np.round(rows[-1][3:],4))
table(A/'equal_source613.csv',rows);table(A/'sources613.csv',per)

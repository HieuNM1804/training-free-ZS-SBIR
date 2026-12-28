from audit import *
rows=[['split','metric','n','same','other','delta','lo','hi','wins','C','plus','minus']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');b=np.load(A.parent/f'P291/source{k}.npz');y=z['y'];g=z['g'];s=b['src'];v=z['ids'];a=z['ptr'];n=np.diff(a);assert np.array_equal(y,g[s])
 result=[]
 for c in np.unique(y):
  J=np.flatnonzero(y==c);pos=np.flatnonzero(n[J]>0);w=J[pos];m=len(J)
  mat=np.zeros((m,m,3),bool);sub=mat[np.ix_(pos,pos)];sets=[set(v[a[i]:a[i+1]])for i in w];classes=[set(g[v[a[i]:a[i+1]]])for i in w]
  sub[:,:,0]=True
  for t in range(len(pos)):
   sub[t,:,1]=[not classes[t].isdisjoint(x)for x in classes];sub[t,:,2]=[not sets[t].isdisjoint(x)for x in sets]
  mat[np.ix_(pos,pos)]=sub
  assert np.all(mat[:,:,2]<=mat[:,:,1]) and np.all(mat[:,:,1]<=mat[:,:,0]);same=s[J,None]==s[J][None,:];other=~same;np.fill_diagonal(same,False)
  for i in np.flatnonzero(same.any(1)&other.any(1)):
   result.append([c,*mat[i,same[i]].mean(0),*mat[i,other[i]].mean(0)])
 x=np.array(result);ref=list(csv.DictReader((A/'overlap.csv').open()))
 for j,tag in enumerate(['both','any_class','any_id']):
  l=100*x[:,1+j];r=100*x[:,4+j];o=[k+1,tag,len(x),l.mean(),r.mean(),*ci(l-r,x[:,0])];rows.append(o);print(o[:3],np.round(o[3:8],5))
  if j==0:assert abs(o[5]-float(ref[k*5]['excess']))<1e-9
 print('loss ratio',100*((1-z['ap'][:,0].astype(float))*(n>0)).sum()/(1-z['ap'][:,0].astype(float)).sum())
table(A/'any_overlap.csv',rows)

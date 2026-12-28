from audit import *
rows=[['split','skip','group','n','votes','pct_bad','null','excess','lo','hi','DD','remove','one','random','gain','glo','ghi','vsone','olo','ohi','vsrandom','rlo','rhi']]
for k in (0,1):
 a=np.load(A/f'{k}effect512.npz');x=a['x'];hist=a['hist'];y=a['y'];r=np.load(A.parent/'P289'/str(k)/'rank289.npz')['q'];z=np.load(A.parent/'P302'/f'{k}.npz');t=np.load(A.parent/'P301'/f'{k}.npz');assert np.array_equal(y,z['y']) and np.array_equal(a['group'],z['group']) and np.array_equal(a['h'],t['h']);assert np.max(abs(x[:,0,:,0]-z['x'][:,:,0]))<1e-4
 for s in (0,1):
  dd,bad,size,n,m,o,u=x[:,s].astype('f8').transpose(2,0,1);dd,m,o,u=[100*w.mean(0) for w in [dd,m,o,u]]
  for tag,g in [('all',r!=0),('in',(r>0)&(r<=32)),('out',r>32),('tail',r>512),('missing',r<0)]:
   null=np.zeros_like(n)
   for y0 in np.unique(y[g]):
    use=g&(y==y0)
    for j in [0,1]:
     pr=np.bincount(bad[j,use].astype(int)+1,minlength=hist.shape[-1]+1)[1:]/use.sum();null[j,use]=hist[j,use]@pr
   st=lambda v:ci(v[g],y[g])[:3]
   row=[k+1,s,tag,g.sum(),size[:,g].mean(),n[:,g].mean()/2,null[:,g].mean()/2,*st((n-null).mean(0)/2),*[a1[g].mean() for a1 in (dd,m,o,u)],*st(m-dd),*st(m-o),*st(m-u)];rows.append(row);print(k,s,tag,np.round(row[4:],2))
table(A/'effects.csv',rows)

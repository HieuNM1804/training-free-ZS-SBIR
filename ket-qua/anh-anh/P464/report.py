from audit import *
for f,h in json.loads((A/'locked.json').read_text()).items():assert sha(A/f)==h
rows=[['ext','group','test','n','events','pct','lo','hi','wins','C','up','down']];checks=[]
for k in [0,1]:
 z=np.load(A/f'pair{k}.npz');a=np.load(A.parent/f'P462/rival{k}.npz');r=np.load(A.parent/f'P458/rank{k}.npz');ii=z['sel'];Y=a['y'];y=Y[ii];w=z['rival'];x=z['x'];eps=1e-12
 assert all(z[f]==a[f]for f in ('qsha','psha','gallery')) and np.array_equal(r['y'],Y) and np.array_equal(w,a['x'][ii,0]) and not a['x'][ii,2].any()
 rank=r['res'][ii,y,0];win=x[:,10]>x[:,11];locked=(x[:,2]>eps)&(x[:,3]>eps);anylock=x[:,8]>0;multi=x[:,7]>eps;unchanged=(x[:,9]==w)&(x[:,0]>eps)
 assert z['err'].max()<eps and np.all(~multi|locked) and np.all(~locked|anylock) and np.all(~anylock|(x[:,4]>eps))
 checks.append([k+1,len(y),int((w!=x[:,9]).sum()),int((x[:,0]<=eps).sum()),z['err'].max()]);print('audit',checks[-1])
 for g,m in [('outside',win&(rank>32)),('deep',win&(rank>512)),('inside',win&(rank<=32)),('loses',~win),('all',rank>0),('unchanged',unchanged&win&(rank>32))]:
  for label,d in [('pair',locked),('any',anylock),('all_names',multi),('boost_top1',x[:,6]<=eps),('strict_boost',x[:,6]==0)]:
   row=[k+1,g,label,m.sum(),d[m].sum(),*ci(100.*d[m],y[m])];rows.append(row)
   if g=='outside' or label=='pair':print(*row[:5],np.round(row[5:8],3))
table(A/'bounds.csv',rows);table(A/'checks.csv',[['split','n','changed','not_strict','max_err']]+checks)

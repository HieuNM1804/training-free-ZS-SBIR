from audit import *
for f,h in json.loads((A/'locked.json').read_text()).items():assert sha(A/f)==h
rows=[['ext','n','pairs','metric','same','other','delta','lo','hi','wins','C','up','down']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');b=np.load(A.parent/f'P449/{k}.npz');I=z['ids'];y=z['y'];t=z['top'];V=z['metrics'];assert all(np.array_equal(z[n],b[n]) for n in ('y','top','w','sel','qsha','psha','gridsha')) and z['err']==0
 n=np.array([sum(np.sum((y==c)&(t==t[i])) for c in np.unique(y[(y!=y[i])&(t==t[i])]) if np.any((y==c)&(t!=t[i]))) for i in range(len(y))]);assert np.array_equal(I,np.flatnonzero(n)) and np.array_equal(n[I],z['n'])
 for i,f in enumerate(('hit32','hit512','log2rank','shared','two_names')):
  a,b=V[:,:,i].T*(1 if i==2 else 100);row=[k+1,len(I),sum(n),f,a.mean(),b.mean(),*ci(a-b,y[I])];rows.append(row);print(*row[:4],np.round(row[4:9],4))
table(A/'results.csv',rows)

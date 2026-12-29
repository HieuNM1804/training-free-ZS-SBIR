from audit import *
v=np.empty((83,6,19));m=[]
for k in (0,1):
 z=np.load(A/f'p675{k}.npz');p=np.load(A/f'p674{k}.npz');assert np.array_equal(z['ids'],p['ids']) and np.allclose(z['checks'],p['checks']);v[z['ids']]=z['v']
assert np.isfinite(v).all() and abs(v[:,:,1:3]).max()<1e-8
rows=[['scale','positive','pairs','coverage','metric','delta','lo','hi','classes_plus','classes_active']];b=np.random.default_rng(42).integers(83,size=(10000,83))
for h,M in enumerate(v.transpose(1,0,2)):
 n=M[:,0];den=n[b].sum(1);assert den.min()>0
 for j,name in enumerate([a+'_'+s for a in ['photo','rand','sketch','text'] for s in ['skew','pos','neg','energy']]+['S-rand','S-sketch']):
  d=M[:,3+j] if j<16 else M[:,3]-M[:,7+(j-16)*4];u=d[b].sum(1)/den
  r=[[1,.5,2][h//2],['other','source'][h%2],int(n.sum()),n.sum()/2656/(1 if h%2 else 15),name,d.sum()/n.sum(),*np.percentile(u,[2.5,97.5]),int((d>0).sum()),int((n>0).sum())];rows.append(r)
  if h==0 or j==0: print(h,r[2],round(r[3],4),name,np.round(r[5:8],7),*r[-2:])
table(A/'results675.csv',rows)

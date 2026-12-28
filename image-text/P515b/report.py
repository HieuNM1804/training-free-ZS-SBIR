from audit import *
rows=[['ext','group','n_pairs','metric','avg','lo','hi','nvalid']];checks=[]
for k in (0,1):
 a=np.load(A/f'terms{k}.npz');b=np.load(A.parent/f'P301/{k}.npz');g=np.load(A.parent/f'P376/{k}.npz');idx=a['idx'];assert np.array_equal(idx,np.load(A.parent/f'P513/pairs{k}.npz')['rows'][:,:2].astype(int).flatten());y=a['y'];assert np.array_equal(y,g['y'][idx])and np.array_equal(a['w'],b['w'][y]);assert np.array_equal(a['psha'],g['psha']);h=a['h'];print('token',np.sum(h!=b['h'][idx]));assert np.array_equal(h,b['h'][idx]);s=a['scores'][:,k].astype(float)*100;err=abs(s[:,0]-g['scores'][idx,k,0].astype(float)*100);print('DD avg/max',err.mean(),err.max());assert err.mean()<.005
 v=s.reshape(-1,2,9).mean(1);w=a['w'].reshape(-1,2);w0=(h.reshape(-1,2,32,1)==w[:,None,None,:]).any((1,2,3));print('zero',np.sum(a['mass']==0,0));checks.append(dict(dd_mean=float(err.mean()),dd_max=float(err.max()),zero=(a['mass']==0).sum(0).tolist()))
 for tag,sub in [('all',np.ones(len(v),bool)),('no_names',~w0&(w>=0).all(1))]:
  data=v[sub];j,l=y.reshape(-1,2)[sub].T;c=int(y.max())+1;B=np.random.default_rng(42).multinomial(c,[1/c]*c,size=10000);boot=lambda x:np.sum((B@np.bincount(c*j+l,x,minlength=c*c).reshape(c,c))*B,1);den=boot(np.ones(len(data)));mask=den>0
  for name,r in zip(['dd','top32','private','common','rmcommon','rmprivate','rm1','own','swap','private-DD','private-top32','own-swap','rmcommon-rm1'],[*data.T,*[data[:,i]-data[:,j0]for i,j0 in [(2,0),(2,1),(7,8),(4,6)]]]):
   row=[k+1,tag,len(data),name,r.mean(),*np.percentile(boot(r)[mask]/den[mask],[2.5,97.5]),int(mask.sum())];rows.append(row);print(*row[:4],np.round(row[4:7],3))
table(A/'effects.csv',rows);(A/'checks.json').write_text(json.dumps(checks,indent=2))

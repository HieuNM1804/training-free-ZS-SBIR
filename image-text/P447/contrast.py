from audit import *
rows=[['ext','group','n','top32','name','both','name_only','any_only','neither','delta','lo','hi','wins','C','up','down']]
for k in range(2):
 z=np.load(A/f'{k}.npz');p=A.parent;a=np.load(p/f'P445/{k}.npz');b=np.load(p/f'P376/{k}.npz');s=z['sel'];r=b['ranks'][s];w=z['w'][s];y=z['y'][s];g=z['delta'];h=z['h'];multi=a['delta'][:,1,0]>1e-12
 assert np.array_equal(s,a['sel']) and np.array_equal(y,b['y'][s]) and np.array_equal(w,b['w'][s])
 inside=(h==w[:,None]).any(1);print('boundary differences',k,sum(inside!=((r[:,0]>0)&(r[:,0]<=32))))
 x=(g[:,:32]>1e-12).any(1);t=g[:,32]>1e-12
 for label,m in [('P445_outside',multi&(r[:,0]>32)),('P445_by_ids',multi&~inside&(w>=0)),('all_outside',r[:,0]>32),('deep',(r>512).all(1)),('inside',inside)]:
  assert np.isfinite(g[m,32]).all();d=100.*t[m]-100.*x[m];row=[k+1,label,int(m.sum()),int(sum(x&m)),int(sum(t&m)),int(sum(x&t&m)),int(sum(t&~x&m)),int(sum(x&~t&m)),int(sum(~x&~t&m)),*ci(d,y[m])];rows.append(row);print(row[:9],np.round(row[9:12],4))
table(A/'contrast.csv',rows)

from audit import *
for f,h in json.loads((A/'locked.json').read_text()).items():assert sha(A/f)==h
rows=[['ext','group','n','measure','value','lo','hi','pos','classes','gain','loss']];ranks=[['ext','group','rank','works','first','n']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');p=A.parent;a=np.load(p/f'P445/{k}.npz');b=np.load(p/f'P376/{k}.npz');s=z['sel'];y=z['y'][s];r=b['ranks'][s];w=z['w'][s];g=z['delta'];h=z['h'];multi=a['delta'][:,1,0]>1e-12
 assert np.array_equal(s,a['sel']) and np.array_equal(y,b['y'][s]) and np.array_equal(w,b['w'][s]) and all(str(a[t])==str(z[t]) for t in ('qsha','psha','gridsha','gallery'))
 assert z['err']<1e-10 and np.allclose(a['M'],z['M'],rtol=1e-9,atol=1e-12) and (z['dd']<0).all() and np.array_equal(np.isnan(g[:,32]),w<0) and np.isfinite(g[:,:32]).all()
 e,j=np.where(h==w[:,None]);assert np.max(abs(g[e,j]-g[e,32]),initial=0)<1e-10
 win=g[:,:32]>1e-12;anyw=win.any(1);av=win.mean(1);first=np.where(anyw,1+win.argmax(1),0);print('err',k,z['err'],len(s),z['dd'].max())
 for tag,m in [('all',y>=0),('multi',multi),('multi_outside',multi&(r[:,0]>32)),('outside',r[:,0]>32),('deep',(r>512).all(1)),('absent',w<0),('known',w>=0)]:
  for label,v in [('any',anyw),('uniform',av),('diff',anyw-av),('top1',win[:,0]),('count',win.sum(1)),('true',g[:,32]>1e-12)]:
   ok=m&(w>=0) if label=='true' else m
   if not ok.any():continue
   row=[k+1,tag,ok.sum(),label,*ci(v[ok].astype(float)*(1 if label=='count' else 100),y[ok])];rows.append(row)
   if label!='count':print(k+1,tag,label,ok.sum(),np.round(row[4:7],3))
  for rank in range(1,33):ranks.append([k+1,tag,rank,win[m,rank-1].sum(),(first[m]==rank).sum(),m.sum()])
table(A/'results.csv',rows);table(A/'ranks.csv',ranks)

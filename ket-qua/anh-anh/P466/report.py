from audit import *
for f,h in json.loads((A/'locked.json').read_text()).items():assert sha(A/f)==h
rows=[['ext','subset','n','DD','FP64bound','KDcheck','relaxed','upper','delta','lo','hi','maxerr']]
for k in (0,1):
 z=np.load(A/f'kd{k}.npz');a=np.load(A.parent/f'P464ap/ap{k}.npz');r=np.load(A.parent/f'P462/rival{k}.npz');d=np.load(A.parent/f'P376/{k}.npz');j=z['sel'];v=z['x'];Y=r['y'];base=d['scores'][:,k,0].astype(float);print('split',k+1,len(base),len(j),base.mean()*100);assert np.array_equal(Y,d['y']) and all(np.array_equal(z[key],a[key])for key in ['sel','qsha','psha','gallery'])
 print('violations',[(x>v[:,4]+1e-10).sum() for x in [a['x'][:,3],base[j],v[:,:3].max(1)]])
 assert np.isfinite(v).all() and (np.maximum.reduce([a['x'][:,3],base[j],v[:,:3].max(1)])<=v[:,4]+1e-10).all()
 for group,m in [('top1miss',r['x'][j,2]==0),('all',j>=0)]:
  def projected(x):return 100*(base.sum()+np.sum((x-base[j])[m]))/len(base)
  diff=np.zeros_like(base);diff[j[m]]=100*(v[m,4]-base[j[m]])
  row=[k+1,group,int(m.sum()),base.mean()*100,*map(projected,[a['x'][:,3],v[:,0],v[:,3],v[:,4]]),*ci(diff,Y)[:3],np.max(abs(v[m,0]-base[j[m]]))*100];rows.append(row);print(row[:3],np.round(row[3:],6))
table(A/'scores.csv',rows)

from audit import *
for f,h in json.loads((A/'locked.json').read_text()).items():assert sha(A/f)==h
rows=[['split','group','n','metric','DD','linear','delta','lo','hi','wins','C','up','down']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');b=np.load(A.parent/f'P376/{k}.npz');v=np.load(A.parent/f'P449/{k}.npz');j=z['S'];y=z['y'];d=z['ap'];f=z['flips'];a=z['auc']
 assert np.array_equal(y,b['y']) and all(str(z[t])==str(v[t]) for t in ('qsha','psha')) and np.array_equal(z['deep'],v['sel'])
 assert np.array_equal(z['pilot'],np.load(A.parent/f'P450/{k}.npz')['idx'])
 print('KD maxerr',abs(d[:,0]-b['scores'][j,k,0]).max(),'KL maxerr',max(z['err']));assert max(z['err'])<1e-10 and np.array_equal(d[:,0],b['scores'][j,k,0])
 assert np.allclose(f[:,0]-f[:,1],f[:,3]-f[:,2],atol=3e-6)
 for tag in ('deep','pilot'):
  s=z[tag];idx=np.searchsorted(j,s); Y=y[s];dd=d[idx];ff=f[idx];assert np.array_equal(j[idx],s)
  pairs=[('ap',dd[:,1],dd[:,2]),('auc',ff[:,2],ff[:,3]),('gain_loss',ff[:,1],ff[:,0]),('KD_vs_direct',dd[:,0],dd[:,1])]
  if tag=='deep':
   r=a[idx,:,v['wrong']];pairs.append(('vs_wrong',r[:,0],r[:,1]))
  for tag2,x,x1 in pairs:
   x=x.astype(float)*100;x1=x1.astype(float)*100;row=[k+1,tag,len(x),tag2,x.mean(),x1.mean(),*ci(x1-x,Y)];rows.append(row);print(*row[:4],np.round(row[4:9],4))
table(A/'results.csv',rows)

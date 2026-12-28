from audit import *
rows=[['ext','role','mAP','delta','lo','hi','win','classes','gain','loss','top1','p200']]
for k in (0,1):
 a=np.load(A/f'terms{k}.npz');v=a['scores'].astype(float)*100;y=a['y'];idx=a['idx'];m,yy,x=read(A.parent/f'P350/residual350a/{k}')
 assert np.array_equal(yy,y) and np.array_equal(idx,m['indices']) and (np.bincount(y)==40).all() and m['psha']==str(a['psha']) and np.isfinite(v).all()
 assert v.shape==(len(y),3,4) and max(a['checks'])<2e-5
 b=v[:,0,0];drift=b-x[:,1,0];print(k,'DD drift',np.mean(drift),abs(drift).mean(),abs(drift).max());assert abs(drift).mean()<.02
 for j,name in enumerate(['DD','distinct','unconditioned','marginals']):
  c=v[:,0,j];row=[k+1,name,c.mean(),*ci(c-b,y),*v[:,[2,1],j].mean(0)];rows.append(row);print(name,np.round(row[2:6],4))
 print('vs marginals',np.round(ci(v[:,0,1]-v[:,0,3],y)[:3],4))
table(A/'scores.csv',rows)

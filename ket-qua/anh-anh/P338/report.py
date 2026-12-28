from audit import *
rows=[['split','stage','role','n','acc','diff','lo','hi','same','other','ratio','change','L','H','norm']]
for k in range(2):
 z=np.load(A.parent/f'P299/{k}.npz');g=np.load(A.parent/f'P291/source{k}.npz');v=np.load(A.parent/f'P301/{k}.npz');ids=z['ids'];keep=np.isin(g['y'],ids);y=g['y'][keep];s=z['s'][keep].astype('f8');src=g['src'][keep];assert np.array_equal(v['y'],g['y']) and np.isfinite(s).all()
 def measure(x):
  acc=100.*(ids[x.argmax(1)]==y);x=x-x.mean(1,keepdims=True);v=np.zeros((len(ids),2))
  for i,a in enumerate(ids):
   m=y==a;val=x[m];p=src[m];n=len(p);eq=p[:,None]==p[None,:];same=eq&~np.eye(n,dtype=bool);assert same.any() and (~eq).any();b=val@val.T;d=b.diagonal();dist=(d[None]+d[:,None]-2*b)/2;v[i]=[dist[same].mean(),dist[~eq].mean()]
  return acc,v,v[:,0]/v[:,1]
 dd=s[:,0];base,dist,ratio=measure(dd)
 for j,stage in enumerate(['8','9','10a','10','11a']):
  c,p,b=s[:,9+j],s[:,14+j],s[:,19+j];J=dd-c-p+b
  for role,val in [('DD',dd),('minus_J',dd-J),('old_cls',c),('old_patch',p),('old_both',b)]:
   acc,d,h=measure(val);row=[k+1,stage,role,len(y),acc.mean(),*ci(acc-base,y)[:3],*d.mean(0),h.mean(),*ci(h-ratio,ids)[:3],np.linalg.norm(J,axis=1).mean()];rows.append(row)
   if j==4:print(*[round(t,6) if isinstance(t,float) else t for t in row])
table(A/'evidence.csv',rows)

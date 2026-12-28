from audit import *
rows=[['ext','group','n','views','miss_all','blocked','percent','low','high','median_lower_rank']]
for k in range(2):
 a=np.load(A/f'terms{k}.npz');ref=np.load(A.parent/f'P497/terms{k}.npz');assert all(np.array_equal(a[key],ref[key]) for key in ('y','idx','qsha','psha'));r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][a['idx']];v=a['obs'];y=a['y'];m=a['wi']>=0;print('validation',len(y),m.sum(),(v[m,0]!=r[m]).sum(),np.abs(v[m,0]-r[m]).max());assert np.max(abs(v[m,0]-r[m]))<=[1,2][k]
 for cut in (32,512):assert np.array_equal(v[m,0]>cut,r[m]>cut)
 assert (v[:,1::2]<=v[:,0::2]).all()
 for threshold in [32,512]:
  j=m&(r>threshold)
  for t,name in enumerate(['DD','DD+22','attn','mlp','DD+6','all']):
   c=v[j,2*t+1];col=c>32;row=[k+1,threshold,int(j.sum()),name,int((v[j,2*t]>32).sum()),int(col.sum()),*ci(100.*col,y[j])[:3],float(np.median(c))];rows.append(row);print(*row[:6],np.round(row[6:],2))
table(A/'bound.csv',rows)

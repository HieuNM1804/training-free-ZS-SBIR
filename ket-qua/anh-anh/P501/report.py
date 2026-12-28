from audit import *
rows=[['ext','group','n','feature','blocked','percent','low','high']]
for k in range(2):
 a=np.load(A/f'terms{k}.npz');r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];v=a['obs'];y=a['y'];m=a['wi']>=0;print('validation',len(y),m.sum(),(v[m,0]!=r[m]).sum(),np.abs(v[m,0]-r[m]).max(),r[~m][:5]);assert (v[m,0]==r[m]).all()
 assert (v[:,1]==v[:,2]).all()
 for threshold in [32,512]:
  j=m&(r>threshold);cols=v[j,1:]>32
  for name,col in zip(['inv_norm','norm','centroid','bias','center_len','raw_centroid','all'],[*cols.T,cols.all(1)]):
   row=[k+1,threshold,int(j.sum()),name,int(col.sum()),*ci(100.*col,y[j])[:3]];rows.append(row);print(*row[:5],np.round(row[5:],2))
table(A/'bound.csv',rows)

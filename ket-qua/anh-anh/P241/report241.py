from audit import *
rows=[['split','arm','mAP','P','ties','raw_diagnostic','delta','lo','hi','pos','c','gross_up','gross_down','repair','harm','in200','out200','ties_pairs','pairs']];names=['CLIP','native_native','Route_native','native_Route','Route_Route','01_Route']
for k in range(2):
 p=A/'pair241a'/str(k)
 if not (p/'done.json').exists():continue
 m,y,x,ch=load(A/'pair241a',k,[(A.parent/'P238'/'cls238d',[0,4,5],[0,9,11])]);x[:,:,4:]/=100
 ck=json.loads((p/'checks241.json').read_text())['route241'];assert all(v['tol']for v in ck.values()); print('checks',max(v['rank']for v in ck.values()))
 for j,b in enumerate([0,1,1,1,1,4]):
  r=[k+1,names[j],*x[:,j,:4].mean(0),*ci(x[:,j,0]-x[:,b,0],y),*x[:,j,4:].mean(0)];rows.append(r);print(*r[:2],np.round(r[2:9],4),np.round(r[13:17],2))
 print('interaction',np.round(ci(x[:,4,0]-x[:,3,0]-x[:,2,0]+x[:,1,0],y)[:3],4))
if len(rows)>1:table(A/'scores.csv',rows)

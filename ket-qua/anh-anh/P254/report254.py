from audit import *
rows=[['split','arm','mAP','P','ties','rawdiagnostic','delta','lo','hi','won','classes','up','down','repair','harm','in200','out200','tiepairs','pairs']]
for k in range(2):
 p=A/'nested254a'/str(k)
 if not (p/'done.json').exists() or not (p/'checksums.json').exists():continue
 m,y,x,ch=load(A/'nested254a',k,[(A.parent/'P243'/'oi243a',[0,1],[0,4]),(A.parent/'P253'/'box253a',[3],[4])]);x[:,:,4:]/=100
 ck=json.loads((p/'checks254.json').read_text())['route254'];assert all(v['tol'] for v in ck.values());assert max(abs(e)for _,u,v in ch for e in u)<.01
 for j,(name,i) in enumerate(zip(['CLIP','all','box','both','remainder','query'],[0,1,1,2,1,2])):
  r=[k+1,name,*x[:,j,:4].mean(0),*ci(x[:,j,0]-x[:,i,0],y),*x[:,j,4:].mean(0)];rows.append(r);print(k+1,name,np.round(r[2:9],4))
if len(rows)>1:table(A/'scores.csv',rows)

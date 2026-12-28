from audit import *
rows=[['split','test','n','mAP','delta','lo','hi','wins','classes','up','down','maxabs']];heads=[['split','group','head','n','shared_fraction','peak','mass']]
for k in (0,1):
 p=A/'inflow265a'/str(k)
 if not (p/'checksums.json').exists():continue
 m,y,x=read(p);v=x[:,:,0];a=np.concatenate([np.load(p/f)['inflow']for f,_ in json.loads((p/'checksums.json').read_text())]);assert np.isfinite(a).all() and a.max()<1.00001
 for g,cond in [('all',v[:,1]>=0),('hard',v[:,1]<20),('rest',v[:,1]>=20)]:
  for j in range(12):heads.append([k+1,g,j,cond.sum(),*a[cond,j].mean(0)])
  print('shares',k+1,g,np.round(a[cond].mean((0,1)),3))
 for name,u,w in [('center',2,1),('common',4,1),('cls',5,1),('vs_shift',2,3),('replay',6,1),('vs_replay',2,6)]:
  d=v[:,u]-v[:,w];row=[k+1,name,len(d),v[:,u].mean(),*ci(d,y),abs(d).max()];rows.append(row);print(k+1,name,np.round(row[3:7]+row[-1:],3))
if len(rows)>1:table(A/'contrasts.csv',rows);table(A/'heads.csv',heads)

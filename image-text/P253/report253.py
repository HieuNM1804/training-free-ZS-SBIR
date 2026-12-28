from audit import *
from data236 import read as ref
rows=[['split','arm','mAP','P','tie','change_vs_P241','lo','hi','won','classes','up','down','d_miss','d_oov','d_matched']];names=['CLIP','native_native','Route_native','native_Route','Route_Route','01_Route']
for k in range(2):
 p=A/'box253a'/str(k)
 if not (p/'done.json').exists():continue
 m,y,x,ch=load(A/'box253a',k,[(A.parent/'P241'/'pair241a',[0],[0])]);x[:,:,4:]/=100
 ck=json.loads((p/'checks253.json').read_text())['route253'];assert all(v['tol']for v in ck.values()); print('checks',max(v['rank']for v in ck.values()))
 a,b,u=read(A.parent/'P241'/'pair241a'/str(k));_,y0,_,h,v,*_=ref(k);assert np.array_equal(y,y0)
 for j in range(6):
  d=x[:,j,0]-u[:,j,0];r=[k+1,names[j],*x[:,j,:3].mean(0),*ci(d,y),d[v&~h[:,0]].mean(),d[~v].mean(),d[h[:,0]].mean()];rows.append(r);print(*r[:2],np.round(r[2:8],3),np.round(r[-3:],3))
if len(rows)>1:table(A/'scores.csv',rows)

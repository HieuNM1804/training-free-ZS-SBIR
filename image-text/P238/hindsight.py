from audit import *
from data236 import read as ref,T
import itertools
rows=[['split','subset','size','mAP','base','lo','hi','npositive','nclass','up','down']]
for k in range(2):
 names,y,x,h,v,ids,top=ref(k);d=x[:,6:17,0]*100
 for tag,ii in [('all',range(11)),('matched',[0,1,2,4,5,7,8,9,10]),('prompts',[0,8,10]),('vision',range(8)),('strength',[0,1,2,5,7,8,9,10]),('two',[0,7])]+[('omit_'+T[i],[j for j in range(11)if j!=i])for i in range(1,11)]:
  u=d[:,ii].max(1);rows.append([k+1,tag,len(ii),u.mean(),*ci(u-d[:,0],y)])
  if not tag.startswith('omit'):print(k+1,tag,round(u.mean(),3))
 print('exclusive',[(t,round((d.max(1)-np.delete(d,j,axis=1).max(1)).mean(),3)) for j,t in enumerate(T)])
 for g in [h[:,0],~h[:,0]&v,~v]:
  a=(d.max(1)-d[:,0])*g;print('gain',round(a.mean(),2),'no repair name anywhere',round((a*~h.any(1)).mean(),2))
 for s in [2,3,4,5,6,7]:print('best subset',s,max((round(d[:,ii].max(1).mean(),3),ii) for ii in itertools.combinations(range(11),s)))
table(A/'hindsight.csv',rows)

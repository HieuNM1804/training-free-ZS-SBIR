from audit import *
from data236 import read as ref, words
from collections import Counter
rows=[['split','group','n','measurable','route_hit','any_hit','all_miss','hard_unique','hard_common','best_posthoc_word_reading','optimistic_total_gain_any_hit']]
for k in [0,1]:
 names,y,x,h,v,u,p=ref(k);q=100*x[:,6,0];w=words();hh=h.any(1);lower=q<20
 for tag,g in [('below20',lower),('20to80',(q>=20)&(q<80)),('above80',q>=80),('all',y>=0)]:
  z=g&v;ids=u[g,0,0];c=Counter(ids);best=100*x[g,6:17,0].max(1); row=[k+1,tag,sum(g),sum(z),100*h[z,0].mean(),100*hh[z].mean(),sum(z&~hh),len(c),sum(t for i,t in c.items() if t>1),best.mean(),((100-q)*z*hh).mean()];rows.append(row);print(k+1,tag,np.round(row[2:],3))
 print('loss below20',np.mean((100-q)*lower),'max signaled correction',np.mean((100-q)*lower*v*(~h[:,0])*(hh)))
table(A/'word_loss236.csv',rows)

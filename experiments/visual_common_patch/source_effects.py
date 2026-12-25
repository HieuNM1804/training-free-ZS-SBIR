"""Post hoc audit only. Compare directional margins, independent of their common score offset."""
from report import load, Bootstrap,write
import numpy as np
meta,z=load();h=z['path_data'][:,7].astype(float);B=Bootstrap(z['class_ids'])
def ci(x):return B.ci(B.total(x))
ans={}
for k in [0,4,5,6,7,8,9,10,11,12]:
 r=h[:,k]-h[:,1];d=(z['ap_all'][:,k].astype(float)-z['ap_all'][:,1])*100
 u=r[:,2]*100; m=r[:,3];c=r[:,4];ns=m+c
 t=ans[meta['modes'][k]]=dict(auc=ci(u),source_other=ci(m),other_neg=ci(c),source_neg=ci(ns),ap=ci(d),other_ap=ci(100*r[:,5]),source_ap=ci(d-100*r[:,5]),source_alone=ci((u>0)*(d<0)*100.),class_alone=ci((u<0)*(d>0)*100.),same_sign=ci((u*d>0)*100.))
 print(meta['modes'][k],[(key, np.round([x['mean'],*x['ci95']],6).tolist()) for key,x in t.items()][:7])
write('interaction.json',ans)

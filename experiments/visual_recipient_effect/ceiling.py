"""Retrospective AP-only bound. No selection, inference or ranking."""
from sides import *
sham,off,both01=100*z['ap_all'][:,[4,5,7]].astype(float).T
out={}
for key,left,right in [('keep_or_cut',f,q1),('photo_cut',p1,both01),('off',f,q0),('photo_off',p0,off),('side',p1,q1),('recipient',f,q),('both_recipient',p,b)]:
 upper=np.maximum(left,right);best=max(left.mean(),right.mean());gap=stat(upper-sham)
 out[key]=dict(bound=stat(upper),gap=gap,above=np.sum(upper>sham),down=np.sum(upper<sham),gain_if_perfect=upper.mean()-best,required_fraction=(sham.mean()+2-best)/(upper.mean()-best),sensitivity=stat(np.abs(left-right)))
 print(key,np.round([best,upper.mean(),gap['mean'],*gap['ci95'],out[key]['required_fraction']],4))
write('result.json',out)

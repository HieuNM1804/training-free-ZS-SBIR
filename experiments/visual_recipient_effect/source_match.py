"""Exploratory matched direction of AP differences, entirely after scoring."""
from sides import *
import re
_,src,cnt=np.unique([re.sub(r'-[0-9]+[.]png$','',a) for a in z['sketches']],return_inverse=True,return_counts=True)
assert len(cnt)==2500 and (cnt>1).sum()==2499
assert all(len(set(bs.y[src==i]))==1 for i in range(2500))
use=cnt[src]>1
def same(left,right):
 a,b=np.sign(left),np.sign(right);assert np.all(a!=0) and np.all(b!=0)
 def rest(code):return np.bincount(code,weights=b)[code],np.bincount(code)[code]
 x,n=rest(src);y,m=rest(bs.y)
 r=np.array([a*b,a*(x-b)/np.maximum(n-1,1),a*(y-x)/(m-n)])[:,use]
 rows=np.array([np.bincount(bs.y[use],weights=50*(v+1))for v in r]).T
 draws=np.vstack([np.ones(25),bs.draws]);s,t,c=((draws@rows)/(draws@np.bincount(bs.y[use]))[:,None]).T
 def stat(v):return np.round([v[0],*np.quantile(v[1:],[.025,.975])],5).tolist()
 return {k:stat(val) for k,val in dict(self=s,sibling=t,other=c,redraw=s-t,source=t-c,difference=s-2*t+c).items()}
a=p-q;b=p1-q1;c=p0-q0
ans={k:same(l,r)for k,(l,r)in dict(main=(a,b),reverse=(b,a),off=(a,c),control=(b,c),self182=(a,a),direct=(b,b),offself=(c,c)).items()}
ans['counts']=[int(use.sum()),int(len(cnt)),int(np.sum(cnt*(cnt-1)))];write('source.json',ans);print(ans)

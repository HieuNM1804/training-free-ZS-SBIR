from audit import *
from itertools import combinations

def bound(x,H):
 # DP for at most 1, 2, 3, 4 intervals, taking a whole tie group at once.
 order=np.argsort(x);end=np.r_[np.diff(x[order])!=0,True]
 S=np.vstack((np.zeros(H.shape[1]),H[order].cumsum(0)[end]))
 opt=np.zeros(len(S));opt[1:]=-np.inf;out=[]
 for _ in range(4):
  opt=(S+np.maximum.accumulate(opt[:,None]-S,axis=0)).max(1);out.append(opt[-1]/len(x))
 return out
rng=np.random.default_rng(42)
for _ in range(30):
 x=rng.integers(0,6,9);H=rng.uniform(size=(9,7));v=bound(x,H)
 for n in range(1,5):
  slow=max(sum(H[(x>l)&(x<=r)].sum(0).max() for l,r in zip((-1,)+c,c+(6,)))/len(x) for c in combinations(range(6),n-1))
  assert abs(slow-v[n-1])<1e-12
rows=[['ext','variable','dd','one','two','three','four','oracle','gain','lo','hi','auc','auc_lo','auc_hi','valid_classes','wins','losses']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');o=np.load(A.parent/f'P453/{k}.npz');y=z['y'];assert np.array_equal(y,o['y']) and np.array_equal(z['scores'][:,k,0],o['scores'][:,k,0])
 X=np.column_stack([z['scores'][:,k,:4],o['scores'][:,k,1:4]]).astype(float)*100
 d=X[:,3]-X[:,0];p=X.max(1);g=ci(p-X[:,0],y)
 for name,x in zip(('sd','mean'),z['gain'][:,1:].T):
  b=bound(x,X);u=[]
  for c in np.unique(y):
   a=x[(y==c)&(d>0)];h=x[(y==c)&(d<0)]
   if len(a)*len(h):u.append(50*(1+np.sign(h[:,None]-a).mean()))
  assert abs(b[0]-X[:,0].mean())<1e-9 and b[3]<=p.mean()+1e-9
  row=[k+1,name,X[:,0].mean(),*b,p.mean(),*g[:3],*ci(np.array(u),np.arange(len(u)))[:3],len(u),sum(d>0),sum(d<0)];rows.append(row);print(row[:2],np.round(row[2:],4))
table(A/'selection.csv',rows)

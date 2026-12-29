from audit import *
from itertools import product
s=(A/'p696.py').read_text();exec(s[s.index('def interval'):s.index('def run')]);rng=np.random.default_rng(42);tested=0
for trial in range(90):
 delta=rng.integers(-2,3,size=(6,7));mask=rng.integers(0,2,size=6).astype(bool);x=rng.integers(-2,3,size=7);p,q=interval(delta,mask);lo=x-p;hi=x+q
 scores=np.array([x+(np.array(b)*mask)@delta for b in product([0,1],repeat=6) if not any(i*j for i,j in zip(b,b[1:]))]);assert np.array_equal(scores.min(0),lo) and np.array_equal(scores.max(0),hi)
 for _ in range(5):
  h=rng.random(7)<.4;h[0]=True;h[-1]=False;hit=h[(-scores).argsort(1)];a=hit.cumsum(1);aps=(a*hit/np.arange(1,8)).cumsum(1)/a.clip(1)
  for n in range(7):
   b,m,u=ub(lo,hi,h,n+1);assert aps[:,n].max()<=b+1e-10 and a[:,n].min()>=m and a[:,n].max()<=u;tested+=len(scores)
print('cases',tested);rows=[['panel','eps','queries','eligible','baseline','upper','headroom','low','high','wins','nc','gross_up','gross_down']];ref=[]
for k in range(2):
 z=np.load(A/f'p696{k}.npz');r=np.load(A/f'p695{k}.npz');p=np.load(A.parent/'P683'/f'p683{k}.npz');v=z['pilot'];y=z['y'];assert np.array_equal(z['idx'],p['idx']) and np.array_equal(y,p['y'])
 e=abs(v[:,0]-p['v'][0,:,k,0]);d=abs(z['ref'][:,0]-r['v'][0,:,:,0,0].flatten());print('replay',k,e.max(),d.max());assert e.max()<2.e-5 and d.max()<1.e-8;ref.append(z['ref'])
 for label,u,g in [(k+1,v,y)]+([('ref',np.concatenate(ref),np.arange(83).repeat(32))] if k else []):
  assert np.isfinite(u).all() and (np.diff(u[:,2::4],axis=1)<=1e-10).all()
  for j,eps in enumerate([.1,.05,0]):
   w=u[:,2+j*4];row=[label,eps,len(g),int(u[:,5+j*4].sum()),u[:,0].mean()*100,w.mean()*100,*ci(100*(w-u[:,0]),g)];rows.append(row);print(label,eps,np.round(row[2:9],6))
table(A/'results696.csv',rows)

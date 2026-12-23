from pathlib import Path
import numpy as np,hashlib
from itertools import combinations
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
z=np.load(d/'cls_vote.npz');y,c=z['y'],z['c'];m=np.load(d/'cls_instance.npy');src=np.load(d/'word_collision.npz')['src'][z['ids']]
assert hashlib.sha256((d/'cls_instance.npy').read_bytes()).hexdigest()=='fb5db1931d017ccb491d6e04c2b7ea61c9c4622e2cdcd0242f9b51d118c419a6'
assert np.array_equal(c[m[m>=0]],y[m>=0]);w=np.random.default_rng(42).multinomial(25,np.ones(25)/25,5000)
win=lambda x:np.mean(x>0)+.5*np.mean(x==0)
def measure(Q):
 S=Q.astype(float)@z['G'].astype(float).T;rows=[];pairs=[]
 for k in range(25):
  ids=np.unique(m[(y==k)&(m>=0)])
  for a in ids:
   g=np.flatnonzero((c==k)&(np.arange(len(c))!=a));diff=S[:,a,None]-S[:,g];v=win(diff[m==a]);r=src[m==a][0];assert len(set(src[m==a]))==1
   ctrl=np.mean([win(diff[src==t]) for t in np.unique(src[y==k]) if t!=r]);rows.append([k,v,ctrl,v-ctrl])
  for a,b in combinations(ids,2):
   u=S[:,a]-S[:,b];pairs.append([k,win(u[m==a,None]-u[m==b])])
 return np.array(rows),np.array(pairs)
def show(a):
 k=a[:,0].astype(int);h=w[:,k];v=h.sum(1)>0;b=h[v]@a[:,1:]/h[v].sum(1,keepdims=True);return 100*np.vstack([a[:,1:].mean(0),np.quantile(b,[.025,.975],0)])
print('source, swap, delta, assignment')
for name,x in zip(z['keys'],z['X']):
 a,b=measure(x);print(name,len(a),len(b),len(np.unique(b[:,0])));print(np.round(np.c_[show(a),show(b)],4))
 if name=='native':base=a.copy(),b.copy()
 else:
  a[:,1:]-=base[0][:,1:];b[:,1:]-=base[1][:,1:];print('change',np.round(np.c_[show(a)[:,2],show(b)],4))

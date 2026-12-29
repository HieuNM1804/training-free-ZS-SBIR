import numpy as np,sys,hashlib
from pathlib import Path
k=int(sys.argv[1]);fs=[Path.cwd().parent/str(i)/'p665.npz' for i in range(2)];a,b=[np.load(f) for f in fs]
assert np.array_equal(a['keys'],b['keys']) and np.array_equal(a['lens'],b['lens']);names=sorted(set(a['names'])|set(b['names']));lens=a['lens'];ix=np.arange(k,len(lens),2);off=np.r_[0,lens.cumsum()];X=[p['x']for p in (a,b)];out=[]
for i in ix:
 l=int(lens[i]);seq=np.arange(1,l+1,dtype=float);C=np.zeros((2,2,l,len(names)));R=np.empty((2,2,l))
 for j,p in enumerate((a,b)):
  x=X[j][:,off[i]:off[i+1]];R[j]=x[:,:,0];C[j][:,:,[names.index(n)for n in p['names']]]=x[:,:,1:]
 assert np.array_equal(C.sum(3)+seq,R)
 def part(i,j,h,t):return ((seq/(R[i,j]*R[h,t]))@(C[i,j]-C[h,t]))*100/l
 d=part(0,1,1,1)-part(0,0,1,0);u=part(1,0,1,1)-part(0,0,0,1);assert abs(d.sum()-u.sum())<1e-9
 out.append([d,u])
np.savez_compressed('p665sum.npz',v=out,names=names,ix=ix,keys=a['keys'][ix],hashes=[hashlib.sha256(f.read_bytes()).hexdigest()for f in fs]);print('done')

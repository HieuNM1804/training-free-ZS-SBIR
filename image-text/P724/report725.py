from audit import *
y=np.repeat(np.arange(83),32);v=np.zeros((83,32,13,3));rows=[['arm','effect','change','lo','hi','wins','nc','up','down']]
for k in (0,1):
 z=np.load(f'p725{k}.npz');o=np.load(f'p724{k}.npz');I=z['ids'];assert np.array_equal(I,o['ids']) and np.array_equal(z['hashes'],o['hashes']);v[I]=z['ap'].reshape(-1,32,13,3)
 e=abs(o['ap'][:,:,2]-z['ap'][:,:,0]);print(k,z['err'],z['ch'],e.mean(),e.max());assert e.mean()<.0001 and z['ch']<1e-4
b=v.reshape(-1,13,3)*100;assert np.isfinite(b).all();q=b[:,1:].reshape(-1,4,3,3).mean(1)-b[:,0:1];both,R,s=q.transpose(2,0,1);A=(both+R-s)/2;B=both-A
for i,n in enumerate(['local','perm','reverse']):
 for name,d in [('both',both),('R_only',R),('s_only',s),('Shapley_R',A),('Shapley_s',B),('s_minus_R',B-A),('s_minus_perm',B-B[:,1:2]),('interaction',both-R-s)]:
  r=[n,name,*ci(d[:,i],y)];rows.append(r);print(n,name,np.round(r[2:5],5))
table(Path(__file__).resolve().parent/'effects725.csv',rows)


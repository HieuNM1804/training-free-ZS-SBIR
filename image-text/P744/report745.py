from audit import *
z=np.zeros((83,2,4,16,5));m=np.zeros((83,16));rs=[['space','comparison','mean','low','high','wins','nclass','up','down']]
for k,h in enumerate(('93abcfbd5833cf1ee245247d89f3d744e6573f87c37b8deed90b4ae6134c4e06','c0cfd3f2f4e6d6b196ca903d71bfe95b2b889378727b6ecb789578d2d5099f4e')):
 p=A/f'p745{k}.npz';assert sha(p)==h;v=np.load(p);I=v['ids'];assert np.array_equal(I,np.arange(k,83,2)) and v['err']<5e-5 and v['hashes'][0]==np.load(A.parent/f'P715/p715{k}.npz')['hashes'][0];z[I]=v['v'];m[I]=v['mass'].reshape(-1,16);print(k,v['err'],v['v'].shape)
assert np.isfinite(z).all() and (m>0).all() and (m<=24/49+1.e-6).all();print('low attention mass',m.mean());y=np.repeat(np.arange(83),16)
for j,n in enumerate(['image','text']):
 u=z[:,j].transpose(1,0,2,3).reshape(4,-1,5);p=u[:,:,0]-u[:,:,1];a=u[:,:,3]-u[:,:,4];v=u[:,:,0]-u[:,:,2]
 for l,w in [('signed',p),('positive',a),('slot',v)]:
  for h,d in [('low',w[0]),('high',w[1]),('all',w[3]),('low-shuffle',w[0]-w[2]),('low-all',w[0]-w[3]),('high-all',w[1]-w[3]),('high-low',w[1]-w[0])]:
   row=[n,l+'_'+h,*ci(d,y)];rs.append(row);print(row[0],row[1],np.round(np.array(row[2:5])*1e6,3),row[5])
table(A/'results745.csv',rs)

from audit import *
H=['4125c6914556f164b5ed622d066ba15a7f4628e35f5a8ff1875244a64c53a373','2053ef6fe3ad4f657b0b7e35e0466351557971698411af935b16cf41309c6cce'];rows=[['mode','outcome','term','mean','lo','hi','wins','classes']];v=np.empty((83,32,2,3,3));x=np.empty((83,32,2,2));y=np.arange(83).repeat(32)
for k in range(2):
 f=A/f'p751{k}.npz';print(sha(f),H[k]);assert sha(f)==H[k];u=np.load(f);o=np.load(A/f'p749eval{k}.npz');b=np.load(A.parent/f'P724/p724{k}.npz');I=u['ids'];assert np.array_equal(o['ids'],I) and np.array_equal(o['hashes'],u['hashes']);v[I]=100*u['v'].reshape(-1,32,2,3,3);x[I]=np.stack([u['negH'],u['pmax']],1).reshape(-1,32,2,2);e=np.abs(v[I,:,:,0,0].reshape(-1,2)-100*b['ap'][:,0,:2]);print('mean max error',e.mean(0),e.max(0));assert e.mean()<.002
assert np.isfinite(v).all() and np.allclose(v[...,0],(15*v[...,1]+v[...,2])/16)
for j,m in enumerate(['entropy','peak']):
 c=x[:,:,1,j]-x[:,:,0,j];factor=np.sign(c)
 for h,n in enumerate(['AP','peer','source']):
  dd,nt=v[...,h].transpose(2,3,0,1)[:,0];d=(v[:,:,1,:,h]-v[:,:,0,:,h])*factor[:,:,None];a,b,w=d.transpose(2,0,1);sel=np.where(c>0,nt,dd)
  for key,s in [('DD',dd),('P376',nt),('selected',sel),('vsDD',sel-dd),('vs376',sel-nt),('win',50+50*np.sign(a)),('rank',(a+b)/2),('shape',(a-b)/2),('direct',w)]:
   r=[m,n,key,*ci(s.ravel(),y)[:5]];rows.append(r)
   if n=='AP':print(m,key,np.round(r[3:6],4))
table(A/'results751.csv',rows)

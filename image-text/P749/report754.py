from audit import *
hashes=['e8cc06bcce6bc2620413afc9b8ea3de4c107f4ca5a17c2878c3b58df604435f2','0508237a797b83ffe54f28fadaabe0d3b3d47ad444b9709c26fbda8be6285855']
X=np.empty((4,83,16,2,2,3));y=np.repeat(np.arange(83),32);rows=[['photo','metric','contrast','mean','lo','hi','wins','nc']]
for k,h in enumerate(hashes):
 f=A/f'p754{k}.npz';assert sha(f)==h;z=np.load(f);p=np.load(A/f'p751{k}.npz');I=z['ids'];err=abs(z['v'][0]-p['v'][:,0]);print(k,err.max());assert np.array_equal(I,p['ids']) and np.array_equal(z['hashes'],p['hashes']) and err.max()<1.e-6; X[:,I]=100*z['v'].astype('f8').reshape(4,-1,16,2,2,3)
assert np.isfinite(X).all() and np.allclose(X[...,0],(X[...,1]*15+X[...,2])/16,atol=.00002)
for h,mode in enumerate(['all','peer','own']):
 dd,nt=X[...,0,h],X[...,1,h];d=nt-dd;donor=.5+.5*np.sign(d[0]);mate=donor[:,:,::-1];ctl=(mate.sum(1,keepdims=True)-mate)/15;assert np.allclose(ctl,np.mean([np.roll(mate,j,axis=1)for j in range(1,16)],axis=0))
 for j,photo in enumerate(['dd','natural','cls','message']):
  delta=d[j];pair=dd[j]+delta*mate
  for key,val in [('DD',dd[j]),('natural',nt[j]),('paired',pair),('vsDD',delta*mate),('vsNatural',delta*(mate-1)),('vsControl',delta*(mate-ctl)),('same_vsControl',delta*(donor-ctl)),('vsUniform',delta*(mate-.5)),('best',np.maximum(dd[j],nt[j]))]:
   r=[photo,mode,key,*ci(val.ravel(),y)[:5]];rows.append(r)
   if h==1:print(*r[:3],np.round(r[3:6],4))
table(A/'results754.csv',rows)

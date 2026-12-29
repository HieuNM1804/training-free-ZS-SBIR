from audit import *
V=np.zeros((83,16,2,2,3));H=np.zeros((83,16,2,2));c=np.arange(83).repeat(32);r=[['endpoint','term','mean','lo','hi','positive','nc','up','down']]
for k in [0,1]:
 f=A/f'p751{k}.npz';assert sha(f)==['4125c6914556f164b5ed622d066ba15a7f4628e35f5a8ff1875244a64c53a373','2053ef6fe3ad4f657b0b7e35e0466351557971698411af935b16cf41309c6cce'][k];z=np.load(f);I=z['ids'];assert np.array_equal(I,np.arange(k,83,2));V[I]=100*z['v'][:,0].reshape(-1,16,2,2,3);H[I]=z['negH'].reshape(-1,16,2,2)
assert np.allclose(V[...,0],(15*V[...,1]+V[...,2])/16)
for h,key in enumerate(['all','peer','own']):
 dd,nt=V[...,0,h],V[...,1,h];d=nt-dd;u=.5+.5*np.sign(d);mate=u[:,:,::-1];other=(mate.sum(1,keepdims=True)-mate)/15;paired=dd+d*mate;control=dd+d*other;entropy=np.where(H[...,1]>H[...,0],nt,dd);best=dd+d*u
 assert np.allclose(best,np.maximum(dd,nt));assert np.allclose(other,np.mean([np.roll(mate,j,axis=1)for j in range(1,16)],axis=0))
 for name,x in [('dd',dd),('nt',nt),('paired',paired),('control',control),('vsDD',paired-dd),('vsP376',paired-nt),('vsControl',paired-control),('entropy',entropy),('oracle',best),('oracle_vsDD',best-dd),('choice_match',50*(1+np.sign(d)*np.sign(d[:,:,::-1])))]:
  row=[key,name,*ci(x.ravel(),c)];r.append(row);print(key,name,np.round(row[2:5],4))
 for n,q in [('dd',dd),('nt',nt),('contrast',d)]:
  w=q-q.mean(1,keepdims=True);t=w*w[:,:,::-1];den=(w*w).mean();r.append([key,n+'_within_class_corr',*ci((t/den).ravel(),c)]);print(key,n,'corr',t.mean()/den)
table(A/'results752.csv',r)

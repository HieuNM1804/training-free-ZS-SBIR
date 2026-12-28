import numpy as np
rng=np.random.default_rng(42);x=rng.normal(size=(12,49,64));a=rng.random((12,49));a/=a.sum(1,keepdims=True)
v=x-x.mean(1,keepdims=True);b=a-a.mean(1,keepdims=True);g=v@v.transpose(0,2,1);p=(g@b[...,None])[...,0]-49/48*np.diagonal(g,axis1=1,axis2=2)*b
for i in range(49):
 j=np.arange(49)!=i;y=x[:,j];z=a[:,j];u=(y*(z-z.mean(1,keepdims=True))[...,None]).sum(1);pred=(v[:,i]*u).sum(1);assert abs(pred-p[:,i]).max()<1e-12
print('588 checks OK')

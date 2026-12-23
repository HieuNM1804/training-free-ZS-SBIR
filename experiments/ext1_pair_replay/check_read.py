"""Numerical reference checks for closed-form changes of normalized patch pooling."""
import numpy as np

def check():
    rng=np.random.default_rng(42)
    worst=0.
    for trial in range(32):
        L=rng.normal(size=(12,49));P=rng.normal(size=(12,49,8));M=rng.normal(size=(96,32))
        def read(z):
            a=np.exp(z-z.max(1,keepdims=True));a/=a.sum(1,keepdims=True)
            return np.einsum('hi,hid->hd',a,P).ravel()@M
        a=np.exp(L);a/=a.sum(1,keepdims=True);u=read(L);n=np.linalg.norm(u);u/=n
        H=a[:,:,None]*(P-(a[:,:,None]*P).sum(1,keepdims=True));J=H.transpose(1,0,2).reshape(49,-1)@M
        np.testing.assert_allclose(J.sum(0),0,atol=2e-14)
        B=(np.log(a).sum(0)-np.log(a))/11
        for z in [B,np.log(a),np.broadcast_to(rng.normal(size=49),a.shape)]:
            delta=np.sum(z[:,:,None]*H,axis=1).ravel()@M
            if np.all(z==z[0]):np.testing.assert_allclose(delta,z[0]@J,atol=1e-12)
            analytic=(delta-(delta@u)*u)/n
            def f(step):
                t=read(L+step*z);return t/np.linalg.norm(t)
            numerical=(f(1e-5)-f(-1e-5))/2e-5
            worst=max(worst,np.linalg.norm(analytic-numerical)/np.linalg.norm(numerical))
    assert worst<1e-8
    print('96 closed-form derivatives OK')
if __name__=='__main__':check()

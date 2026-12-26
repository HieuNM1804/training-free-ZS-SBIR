"""P212, evaluator only. Closed outer cones imply conservative lower bounds."""
import numpy as np

PI=np.pi

def cones(A,B,tol=1e-5):
    # b * H = B - a * A. Allow independent l-infinity errors in A, B.
    # Both perturbed generators lie in disks of this radius. If the union of
    # direction intervals fits inside a half-plane, their cone does too.
    u=np.stack((B,-A),1)
    z=np.linalg.norm(u,axis=-1)
    arg=np.arctan2(u[...,1],u[...,0]);d=(arg[:,1]-arg[:,0]+PI)%(2*PI)-PI
    radius=tol*np.sqrt(2.)
    r=np.arcsin(np.minimum(radius/np.maximum(z,1e-100),1.))
    low=np.minimum(-r[:,0],d-r[:,1]);high=np.maximum(r[:,0],d+r[:,1])
    free=(z.min(1)<=radius)|(high-low>=PI-1e-11)
    return arg[:,0]+(low+high)*.5,np.where(free,PI,(high-low)*.5)

def lower(A,B,weight,tol=1e-5):
    # All boundaries and the two vertical axes suffice for nonnegative weights.
    mid,rad=cones(A,B,tol)
    axis=np.r_[mid-rad,mid+rad,PI/2,-PI/2]
    axis=np.r_[axis,axis+PI]
    miss=np.abs((axis[:,None]-mid+PI)%(2*PI)-PI)>rad+1e-11
    cost=miss@weight
    signed=(miss[:len(axis)//2]&miss[len(axis)//2:])@weight
    return np.stack([cost.min(0),cost[np.cos(axis)>=-1e-10].min(0),
                     cost[np.cos(axis)<=1e-10].min(0),signed.min(0)])

def test():
    rng=np.random.default_rng(42)
    for _ in range(500):
        A=rng.normal(size=(12,2));H=rng.normal(size=2)
        a,b=rng.lognormal(size=(2,12,1));B=a*A+b*H
        A+=rng.uniform(-1e-5,1e-5,A.shape);B+=rng.uniform(-1e-5,1e-5,B.shape)
        w=np.ones((12,1));cost=lower(A,B,w)
        assert np.all(cost[[0,1+int(H[0]<0),3]]==0)
        theta=np.arange(500)*2*PI/500
        m,r=cones(A,B)
        assert cost[0,0]<=(np.abs((theta[:,None]-m+PI)%(2*PI)-PI)>r).sum(1).min()
    A=np.array([[1.,0.],[-1.,0.]])
    B=np.array([[-1.,.1],[1.,-.1]])
    out=lower(A,B,np.array([[1.,9.],[1.,2.]]));assert (out[0]==[1,2]).all() and (out[-1]==0).all()
    assert not lower(A,A,np.eye(2)).any()
    print('Cones OK')
if __name__=='__main__':test()

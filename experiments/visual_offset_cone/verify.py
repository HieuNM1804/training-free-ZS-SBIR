"""Independent geometric check with tangent rays and half-plane tests."""
from check import load,lower,np,read,out

def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
def verify(A,B,w):
    r=1e-5*np.sqrt(2)
    v=np.stack([B,-A],1);norm=np.linalg.norm(v,axis=2,keepdims=True)
    unit=v/np.maximum(norm,1e-90);sn=np.minimum(1,r/np.maximum(norm,1e-90));cs=np.sqrt(1.-sn*sn)
    turn=np.stack([-unit[...,1],unit[...,0]],-1)
    rays=np.concatenate([cs*unit+sn*turn,cs*unit-sn*turn],1)
    free=norm.min((1,2))<=r
    # A valid boundary is a ray with all other rays to its left or right.
    m=cross(rays[:,:,None],rays[:,None]);L=(m>=-2e-11).all(2);R=(m<=2e-11).all(2)
    cand=np.vstack([rays.reshape(-1,2),[0.,1.],[0.,-1.]])
    cand=np.vstack([cand,-cand]);g=cross(rays[None],cand[:,None,None])
    miss=(((g < -2e-11)&L)|((g>2e-11)&R)).any(2)&(~free)
    cost=miss@w;k=len(miss)//2
    return np.array([cost.min(0),cost[cand[:,0]>=-1e-10].min(0),cost[cand[:,0]<=1e-10].min(0),((miss[:k]&miss[k:])@w).min(0)])
if __name__=='__main__':
    for t,rows in [('P207',[('NativeQOff','CLIP'),('SketchOn','Best202')]),('P206',[('PProfile','Best202'),('VisualCross','Best202'),('QProfile','Best202')])]:
        S,n,y,V,ap,groups,labels=load(t)
        for f,g in rows:
            a,b=map(n.index,(f,g));W=np.c_[np.ones(len(y)),np.maximum(0,ap[:,b]-ap[:,a])];cnt=0
            for j in groups:
                args=V[j,a],V[j,b],W[j];p=verify(*args);q=lower(*args)
                assert np.allclose(p,q,atol=1e-11,rtol=0),(t,f,p,q)
                cnt+=int(p[0,0])
            assert cnt==read(out/'decision.json')['results'][f+'->'+g]['source']['count']
            print('checked',t,f,g,cnt)

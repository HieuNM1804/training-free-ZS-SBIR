"""Independent numpy checks of the chord bound, including ties and negative cosines."""
import numpy as np

def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
def blend(a,b,t):return unit((1-t)*a+t*b)
def ap(score,p):
    y=p[np.argsort(-score,kind='stable')]
    return (y*y.cumsum()/np.arange(1,len(p)+1)).sum()/y.sum()
def verify():
    rng=np.random.default_rng(42);cnt=0
    for k in range(128):
        d=3+k%8;a,b=unit(rng.normal(size=(2,d)));c,e=unit(rng.normal(size=(2,13,d)))
        if k%3==0:b=a.copy()
        if k%5==0:e=c.copy()
        if k%2==0:c[1]=c[0];e[1]=e[0]
        p=np.arange(len(c))%3==1;v=np.sqrt((1+(c*e).sum(1))/2);best=0
        for j in range(8):
            q=blend(a,b,j/8);r=blend(a,b,(j+1)/8);u=np.sqrt((1+q@r)/2)*v
            z=np.stack([c@q,c@r,e@q,e@r]);lo=z.min(0);hi=z.max(0)
            L=np.minimum(lo,lo/u)-1e-10;H=np.maximum(hi,hi/u)+1e-10
            ub=ap(np.where(p,H,L),p);best=max(best,ub)
            for t in [0.,1.,rng.random()]:
                s=blend(c,e,rng.uniform(size=(len(c),1)))@blend(a,b,(j+t)/8)
                assert np.all((s>=L)&(s<=H)) and ap(s,p)<=ub+1e-12
                cnt+=1
        assert ap(c@a,p)<=best+1e-12
    print(cnt,'chord bounds OK')
if __name__=='__main__':verify()

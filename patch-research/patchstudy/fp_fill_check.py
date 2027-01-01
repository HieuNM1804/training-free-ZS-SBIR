"""Check numerical reproducibility of the support of a shuffled gray field."""
from negative_space_encode import Space,odd,relocate,permutation,cv2,load,paths,data,encode
from direct_core import t,np,save,init
from enclosure import reconstruction
import hashlib


def det(gray):
    white=gray>=128
    if white.all():return np.zeros_like(white,dtype=np.float32)
    d=cv2.distanceTransform(white.astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    # Squared pixel distances are integers on a grid. Use the same value at equal radii.
    d2=np.rint(d.astype(np.float64)**2)
    assert abs(d2-d.astype(np.float64)**2).max()<.1
    edge=d2.copy()
    edge[1:-1,1:-1]=0
    b=reconstruction(edge,d2,method='dilation',footprint=np.ones((3,3),np.uint8))
    return np.where(white,1-np.sqrt(b/np.maximum(d2,1)),0).astype('float32')


class Canonical(Space):
    def __getitem__(self,i):
        raw=super(Space,self).__getitem__(i)
        g=cv2.cvtColor(raw.numpy(),cv2.COLOR_RGB2GRAY)
        return raw,t.from_numpy(det(g)),t.from_numpy(g<128)


def audit():
    files=paths('sketchy_1')[3]
    ds=Space(files)
    checks={}
    for k in (77,221,347,560,620):
        samples=[]
        for _ in range(24):
            raw,a,m=ds[k]
            g=cv2.cvtColor(raw.numpy(),cv2.COLOR_RGB2GRAY)
            exact=det(g)
            samples.append((a.numpy(),exact))
        white=(raw.numpy()==255).all(-1)
        x,y=np.array(samples).transpose(1,0,2,3)
        assert np.array_equal(y,y[:1].repeat(len(y),0))
        delta=abs(x-y)
        holes=(x>0)!=(y>0)
        vals=dict(raw_count=len(np.unique(x.reshape(len(x),-1),axis=0)),
                  exact_count=len(np.unique(y.reshape(len(y),-1),axis=0)),
                  max_abs=float(delta.max()),max_support=int((holes&white).sum((1,2)).max()),
                  min_support=int((holes&white).sum((1,2)).min()),
                  raw_variable=int(((x>0).any(0)&(x==0).any(0)&white).sum()),
                  largest=float(x[holes].max()) if holes.any() else 0)
        checks[k]=vals
        print(k,vals)
    save('fp_fill_check','numeric',checks)


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    audit()

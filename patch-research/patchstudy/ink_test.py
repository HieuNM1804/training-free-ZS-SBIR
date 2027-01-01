"""Independent small-data checks of RGB layout, class ties and within-sketch AUC."""
import numpy as np
import torch as t
from ink_encode import mapping,patches,fold
from ink_measure import preferences,auc_rows,assess

def test():
    t.set_num_threads(1)
    rng=np.random.default_rng(84)
    rgb=t.tensor(rng.integers(0,256,(224,224,3),dtype=np.uint8))
    rgb[:32,:64]=255
    maps=mapping()
    v=patches(rgb)
    x=fold(v[:,maps].permute(1,0,2,3))
    assert t.equal(fold(v)[0],rgb)
    for p in range(49):
        i,j=divmod(p,7)
        sl=(slice(32*i,32*i+32),slice(32*j,32*j+32))
        u=rgb[sl]
        assert t.equal(u.flip(0,1),x[1][sl])
        for h in range(2):
            out=x[h][sl].reshape(1024,3)
            assert t.equal(u.reshape(1024,3)[maps[h]],out)
            assert t.equal(out[maps[h].argsort()],u.reshape(1024,3))
    la=t.tensor([0,1,1,0,1,2,2,2])
    k=t.tensor([[[[0,1,2,3],[5,6,0,7],[3,2,4,5]]]])
    assert preferences(k,la,3).tolist()==[[[-1,2,1]]]
    n=514
    values=rng.integers(0,15,size=(n,7,49)).astype(float)
    y=rng.integers(0,5,n)
    s=rng.integers(-1,5,size=(n,4,49))
    a=s.copy()
    a[:,:,::3]=rng.integers(0,5,size=a[:,:,::3].shape)
    for i in range(n):
        s[i,:,1]=a[i,:,1]=y[i]
        s[i,:,2]=a[i,:,2]=(y[i]+1)%5
    values[:,3,1:3]=1
    top=np.where(values[:,3:4]>0,values,-np.inf).argmax(2)
    m=assess(values,top,s,a,y,{'all':y>=0})['all']
    pos=(s[:,0]==a[:,0])&(s[:,0]==y[:,None])&(values[:,3]>0)
    neg=(s[:,0]==a[:,0])&(s[:,0]!=y[:,None])&(s[:,0]>=0)&(values[:,3]>0)
    v=auc_rows(values,pos,neg,values[:,3])
    checks=0
    actual=np.zeros((3,n))
    for i in range(n):
        P=np.flatnonzero(pos[i]);N=np.flatnonzero(neg[i])
        diffs=[(u,v0) for u in P for v0 in N]
        nearest=[(u,min(N,key=lambda g:abs(values[i,3,g]-values[i,3,u]))) for u in P]
        for col in [0,1,2,3,4,5,6]:
            for j,row in enumerate([diffs,nearest]):
                def cmp(u,g):
                    return float(values[i,col,u]>values[i,col,g])+.5*(values[i,col,u]==values[i,col,g])
                score=sum(cmp(*pair) for pair in row)*100/len(row)
                assert abs(v[i,col,j]-score)<1e-8
                checks+=1
        best=max(np.flatnonzero(values[i,3]>0),key=lambda g:values[i,0,g])
        actual[:,i]=v[i,0,0],v[i,0,1],100*(best in P)
    for key,col in zip(['auc','near','hit'],actual):
        assert abs(m[key]['mean'][0]-col.mean())<1e-5
    print('RGB and inverse permutation checks',49*2,'AUC checks',checks,'summary rows',n)

if __name__=='__main__':test()

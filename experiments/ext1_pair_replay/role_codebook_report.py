"""Label-assisted compressed-code capacity. Never exports any prediction rule."""
from .role_leader_report import d,p,sha,np,r,y

def report():
    a=np.load(d/'role_b1atoms.npz');assert a['ref']==sha(d/'native_support.npz') and a['code']==sha(p.with_name('role_b1atoms.py'))
    q=np.load(d/'role_bsignmap.npz')['idx'];x=a['atoms'][0,:,:,0].astype(float);src=r['s'];g=r['g'];ids=np.unique(src)
    assert np.array_equal(np.bincount(y*601+q[:,0],minlength=601*25).reshape(25,-1),a['counts'][0])
    native=x[y,q[:,0]];err=abs(native-np.load(d/'role_baxis.npz')['data'][:,4]);assert err.max()<2e-5
    print('head,recon err max/mean,class ceiling',native.mean()*100,err.max(),err.mean(),100*x[y].max(1).mean())
    fold=np.full(len(g),-1);rng=np.random.default_rng(42)
    for j in range(25):fold[rng.permutation(ids[g[ids]==j])]=np.arange(100)%2
    for width in (1,2):
        code,z=np.unique(q[:,:width],axis=0,return_inverse=True);z=z.reshape(-1);n=len(code)
        def fit(keep):
            c=np.bincount((25*z+y)[keep],minlength=25*n).reshape(n,25)
            reward=c@x;choice=reward.argmax(1);choice[c.sum(1)==0]=code[c.sum(1)==0,0]
            own=np.take_along_axis(reward,code,1).argmax(1)
            return np.stack([code[np.arange(n),own],choice]),c.sum(1)>0
        full,seen=fit(np.ones(len(z),bool));assert seen.all();cross=np.zeros_like(full[:,z]);present=np.zeros(len(z),bool)
        for side in range(2):
            hold=fold[src]==side;other,has=fit(~hold);cross[:,hold]=other[:,z[hold]];present[hold]=has[z[hold]]
        for name,pred in [('oracle',full[:,z]),('held',cross)]:
            score=x[y,pred];print(width,name,'paired vs all AP',np.round(score.mean(1)*100,6),'supported',present.sum(),'outside',sum((pred[1,:,None]!=q[:,:width]).all(1)))
if __name__=='__main__':report()

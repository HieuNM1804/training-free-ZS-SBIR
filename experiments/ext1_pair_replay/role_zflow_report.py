"""Cost-weighted origin of effective negative crossings, normalized per query."""
from .role_zcover_report import p,d,np,sha,line,intervals,read as cover


def check_identity():
    from itertools import combinations,permutations
    def rank(pos,order):
        pos=np.array(pos)
        r=np.sort(pos+1)
        b=np.searchsorted(pos,np.array(order))
        return r,b,(np.arange(1,len(pos)+1)/r).mean()
    examples=[]
    for pos in combinations(range(6),3):
        for neg in permutations(sorted(set(range(6))-set(pos))):
            examples.append(rank(pos,neg))
    r,b,a=[np.stack(v) for v in zip(*examples)]
    for v,h,z in examples:
        F=np.cumsum(np.arange(1,4)/(3*r*v),axis=1)
        F=np.pad(F,((0,0),(1,0)))
        delta=F[:,h]-np.take_along_axis(F,b,1)
        np.testing.assert_allclose(delta.sum(1),z-a,atol=1.e-12)
        assert np.array_equal(np.sign(delta),np.sign(h-b))


def read():
    prev,n=cover()
    f=np.load(d/'role_zflow.npz')
    for k in ['cache','g','src','gpu','seed','ref','nt','rm','ck']:
        np.testing.assert_array_equal(f[k],prev[k])
    assert f['body']==prev['sets'] and f['code']==sha(p.with_name('role_zflow.py'))
    assert f['err']<1.e-10 and f['sums'].shape==(25,2,3,len(f['keys']))
    target=np.stack([np.load(d/'role_zwinner.npz')['baseline'][:,0],
                     np.load(d/'role_zset.npz')['ap'][0,:,0],
                     np.load(d/'role_zset_ctrl.npz')['ap'][1,:,0]],1)
    np.testing.assert_allclose(f['ap'],target,rtol=0,atol=3.e-7)
    v=f['sums']
    np.testing.assert_allclose(v[:,:,2,0],np.column_stack([n,n]),atol=1.e-7,rtol=0)
    np.testing.assert_allclose(v[:,:,0,0]-v[:,:,1,0],
                               prev['sums'][:,:,[5,10]].sum(1),atol=1.e-8,rtol=0)
    assert v.min()>=0 and (v<=1.0002*v[:,:,:,:1]+1.e-8).all()
    return f,n


def main():
    check_identity()
    f,n=read()
    print(sha(d/'role_zflow.npz'),f['gpu'],f['err'])
    for j,mode in enumerate(['set','power']):
        for h,tag in enumerate(['gain','damage','base']):
            m=f['sums'][:,j,h]
            print(mode,tag,'total',line(intervals(np.column_stack([n,100*m[:,0]]))[0]))
            est=intervals(np.column_stack([m[:,0],100*m[:,1:]]))
            for key,item in zip(f['keys'][1:],est,strict=True):
                print(key,line(item))
    for key in ('past200','mass_not_raised','past_half','past_all'):
        col=list(f['keys']).index(key)
        v=f['sums'][:,:,1]
        print(key,'> .5 both?',all(intervals(np.column_stack([m[:,0],m[:,col]]))[0,1]>.5
                                    for m in v.transpose(1,0,2)))


if __name__=='__main__':
    main()

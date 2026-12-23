"""After scoring only. Two independent, exactly balanced samples of the token extension."""
import json
from itertools import permutations
from .role_b1coverage_report import d,p,np,sha,summary


def read(seed):
    name = 'role_b1fold'+('_44' if seed==44 else '')
    path = d/(name+'.npz')
    f = np.load(path)
    r = np.load(d/'role_b1shape.npz')
    for key in ('g','src','inv','nt','ec','gpu','ck','evaluator','ref','cache'):
        np.testing.assert_array_equal(f[key],r[key])
    for key,stem in [('code',name),('body','role_b1fold'),('rm','refine_measure')]:
        assert f[key]==sha(p.with_name(stem+'.py'))
    assert f['seed']==seed and f['check'].max()<1.e-4 and f['errors'].max()<1.e-6
    ids = np.r_[np.full(601,-1),np.random.default_rng(seed).permutation(32520)%8]
    np.testing.assert_array_equal(ids,f['ids'])
    assert (np.bincount(ids[601:])==4065).all() and np.all(ids[:601]==-1)
    assert f['sums'].shape==(8,25,4)
    print(name,sha(path),f['gpu'],f['check'].max(),f['errors'].max())
    return f


def test_partition():
    # Show the exact conditional estimand on a tiny universe with nonlinear utility.
    def utility(items):
        return sum(v**2 for v in items)+19*int({0,2}.issubset(items))
    all_items = set(range(6))
    for target in range(6):
        observations = []
        for a in permutations(all_items):
            bins = [a[2*k:2*k+2] for k in range(3)]
            vals = [utility(x) for x in bins]
            j = next(i for i,x in enumerate(bins) if target in x)
            observations.append((sum(vals)-vals[j])/2-vals[j])
        rest = all_items-{target}
        alt = [utility([u,b])-utility([u,target]) for u in rest for b in rest-{u}]
        np.testing.assert_allclose(np.mean(observations),np.mean(alt),atol=1.e-11,rtol=0)


def main():
    test_partition()
    annot = d/'role_b1coverage.json'
    assert sha(annot)=='8119293384855024b35671f2f82b0137e69f16e4cb39ebc67b2cce2bb8431fa9'
    names = json.loads((d.parent/'ext1-visual-error-audit/results/zero.json').read_bytes())['classes']
    mapping = json.loads(annot.read_bytes())['indices']
    ids = np.array([mapping[s.replace('_',' ')] for s in names])
    added = ids>=601
    inside = (ids>=0)&~added
    labels = np.flatnonzero(added)
    assert len(labels)==6 and inside.sum()==18
    ref = np.load(d/'role_metricshift.npz')
    n = ref['n']
    product,z = ref['sums'][[2,5]][:,:,[0,2]]
    arrays = []
    for seed in [43,44]:
        f = read(seed)
        np.testing.assert_array_equal(np.bincount(f['g'][f['src']]),n)
        group = f['ids'][ids[labels]]
        assert (group>=0).all()
        scores = f['sums'][:,:,[0,2]]
        assert np.all((scores>=0)&(scores<=n[None,:,None]+1.e-5))
        q = scores[group,labels]
        ctrl = (scores[:,labels].sum(0)-q)/7
        x = np.zeros((2,25,2))
        x[0,labels],x[1,labels] = q,ctrl
        arrays.append(x)
        print('panels / full mAP and mAP200',(100*scores.sum(1)/n.sum()).round(5))
        for tag,mask in [('old 18',inside),('outside 7',~inside)]:
            diff = 100*(scores-z)/n[None,:,None]
            print(tag,'median delta across all class-panel cells',np.median(diff[:,mask],axis=(0,1)).round(5))
            print(tag,'median across class after panel averaging',np.median(diff[:,mask].mean(0),axis=0).round(5))
        print('name group, rank by damage, z-product, named-product, other-product, other-named both depths')
        for k,j in enumerate(labels):
            rank = 1+int((scores[:,j,0]<q[k,0]).sum())
            v = np.vstack([z[j]-product[j],q[k]-product[j],ctrl[k]-product[j],ctrl[k]-q[k]])
            print(names[j],int(group[k]),rank,(100*v.T/n[j]).round(5).tolist())
        summary('other minus named',x[1]-x[0],n,added)
    q,ctrl = np.mean(arrays,axis=0)
    summary('two seeds, named vs product',q-product,n,added)
    summary('two seeds, other vs product',ctrl-product,n,added)
    summary('two seeds, other vs named',ctrl-q,n,added)
    print('average delta from product plus conditional contrast')
    for j in labels:
        print(names[j],(100*np.r_[q[j]-product[j],ctrl[j]-q[j]]/n[j]).round(5))


if __name__=='__main__':
    main()

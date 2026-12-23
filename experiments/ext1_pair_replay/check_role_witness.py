"""Cross-check witness identity and the strongest counterfactual in a small bank."""
from .role_b1witness import t,np,observed,leading


def test():
    t.set_num_threads(1)
    rng = np.random.default_rng(42)
    n = 57
    p = rng.dirichlet(np.ones(9),n)
    bank = rng.normal(size=(47,9))
    lab = np.arange(len(bank))%5
    top,rate = leading(t.tensor(p),t.tensor(bank),t.tensor(lab))
    ref = np.argmax(p[:,None,:]*bank,axis=2)
    np.testing.assert_array_equal(top,ref)
    for c in range(5):
        v = np.stack([np.bincount(r[lab==c],minlength=9) for r in ref])/(lab==c).sum()
        np.testing.assert_allclose(rate[:,c].numpy(),v)
    a,b = rng.integers(len(bank),size=(2,n))
    i,j = np.zeros(n,int),np.ones(n,int)
    v = observed(*(t.tensor(x) for x in [p,bank[a],bank[b],i,j,np.zeros(n),np.zeros(n)]))
    for l in range(n):
        w = ref[l,b[l]]
        z = p[l]*(bank[a[l]]-bank[b[l]])
        outside = w>=2
        def removable(k):
            return bool(np.delete(z,k).sum()>0)
        alone = outside and z[:2].sum()+z[w]<=0
        need = outside and removable(w)
        same = w==ref[l,a[l]]
        target = (outside,alone,need,alone and need,any(removable(k) for k in range(2,9)),
                  same,w==p[l].argmax(),w==bank[b[l]].argmax(),bank[a[l],w]>0,
                  alone and need and not same,alone and need and same)
        np.testing.assert_array_equal(v[l,:11].numpy(),target)
    print('Observable name and all single-coordinate removal checks OK')


if __name__=='__main__':
    test()

"""Exact two-choice comparison with unequal source weights, ties and logit offsets."""
from .role_b1auc import compare,t,np


def test():
    t.set_num_threads(1)
    rng = np.random.default_rng(42)
    k,n = 7,11
    a = rng.integers(-3,4,(k,k,n)).astype(float)
    a[:,1] = a[:,2]
    w = rng.integers(0,5,(k,n)).astype(float)
    w /= w.sum(1,keepdims=True)
    got = compare(t.tensor(a),t.tensor(w)).numpy()
    def success(z):
        return (np.sign(z)+1)/2
    for i,j in np.ndindex(k,k):
        x = a[i,i]-a[i,j]
        y = a[j,i]-a[j,j]
        result = [(w[i]@success(x)+w[j]@success(-y))/2,w[i]@success(x[:,None]-y[None,:])@w[j]]
        np.testing.assert_allclose(got[i,j],result,rtol=0,atol=1.e-12)
    shifted = a+rng.integers(-6,7,(1,k,1))+rng.integers(-6,7,(k,1,n))
    again = compare(t.tensor(shifted),t.tensor(w)).numpy()
    np.testing.assert_allclose(got[:,:,1],again[:,:,1],atol=1.e-12,rtol=0)
    assert not np.allclose(got[:,:,0],again[:,:,0])
    print('Pair margins checked against all pairs, common offsets, equal names and ties')


if __name__=='__main__':
    test()

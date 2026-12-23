"""Weighted precision with ties and unequal numbers of sketches per source."""
from .role_b1paired import t,np,weighted_ap,name_ap,stats


def test():
    t.set_num_threads(1)
    rng = np.random.default_rng(42)
    def exact(s,c,y,w):
        same = y==c
        total = 0.
        for j in np.where(same)[0]:
            mask = s>=s[j]
            total += w[j]*w[mask&same].sum()/w[mask].sum()
        return total/w[same].sum()
    for i in range(3):
        r = rng.integers(0,5,(17,8)).astype(float)
        q = rng.integers(0,6,(13,8)).astype(float)
        if i==0:
            r[:] = 1
        if i==1:
            q[:] = 1
        w = rng.random(17)+.1
        x,y = np.arange(len(q))%3,np.arange(len(r))%3
        R,Q,W,X,Y = (t.tensor(v) for v in (r,q,w,x,y))
        table = name_ap(R,Y,W)
        ref = np.array([[exact(s,c,y,w) for s in r.T] for c in range(3)])
        np.testing.assert_allclose(table.numpy(),ref,rtol=0,atol=1.e-12)
        a,err = stats(Q,X,table,R,Y,W)
        assert err<1.e-12
        for j,row in enumerate(q):
            v = ref[x[j],np.argsort(-row,kind='stable')]
            regret = np.dot(v.max()-np.maximum.accumulate(v)[:-1],np.diff(np.log(np.arange(1,9))))/np.log(8)
            target = [v[0],exact(r@row,x[j],y,w),v.max(),regret]
            np.testing.assert_allclose(a[j].numpy(),target,rtol=0,atol=1.e-12)
    print('Cross-domain name analysis agrees with independent threshold enumeration')


if __name__=='__main__':
    test()

"""Does a test of exchange between distinct patches survive self-mass control?"""
import numpy as np
from .role_writebind_report import features, table, base, effect, n


def main():
    f = features('role_writeoff')
    b = features('role_writebind')
    assert f['modes'].tolist() == ['00'] and b['modes'].tolist() == ['00','11']
    table(f)
    np.testing.assert_allclose(f['means'][:,1],f['means'][:,2],rtol=0,atol=1.e-12)
    np.testing.assert_allclose(f['means'][:,1],b['means'][:,1],rtol=1.e-7,atol=1.e-10)
    assert np.all((f['means'][:,0]>=0) & (f['means'][:,0]<=b['means'][:,0]))
    print('remaining relative KL', f['means'][:,0]/b['means'][:,0])
    full, fixed = b['sums'][0], f['sums'][0]
    print('mAP P100 source mAP200 P200')
    for k,a in [('O',base),('H',fixed),('P',full)]:
        print(k, np.round(100*a.sum(0)/n.sum(0),6))
    effect('O - H', base-fixed)
    effect('H - P', fixed-full)
    effect('O - P', base-full)
    effect('(O - H) - (H - P)', base-2*fixed+full)


if __name__ == '__main__':
    main()

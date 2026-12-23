"""Attribution to encoder side, using only the four observed rankings per query."""
from .role_gaprun_report import np,p,d,sha,summary

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];diff=[]
    for i,k in enumerate('bn'):
        name=['radexact','radorder'][i];tag='role_'+k+name;a=np.load(d/(tag+'.npz'));t='WN'[i]
        assert a['code']==sha(p.with_name('role_b'+name+'.py')) and a['caller']==sha(p.with_name(tag+'.py'))
        assert a['ck']==r['ck'] and a['ref']==sha(d/'native_support.npz') and a['ev']==r['ev'] and a['dev']==str(i)
        np.testing.assert_array_equal(a[t+'0q'],r[t][:,:2]);diff.append([])
        for j in '12':
            x,q,g,b=[a[t+h][:,0].astype(float) for h in ('0q',j+'q',j+'g',j+'both')]
            Q=.5*(q-x+b-g);G=.5*(g-x+b-q);J=b+x-q-g
            np.testing.assert_allclose(Q+G,b-x,atol=1e-12);np.testing.assert_allclose(Q-G,q-g,atol=1e-12)
            print(t,j);diff[i].append([q-g,J,b-x])
            for label,v in [('sketch',Q),('photo',G),('sketch-photo',q-g),('interaction',J),('net',b-x)]:summary(y,label,v)
        summary(y,'order-mass interaction contrast',diff[i][0][1]-diff[i][1][1])
    for j,h in enumerate(['side','interaction','net']):summary(y,'Z-W '+h,diff[1][0][j]-diff[0][0][j])
if __name__=='__main__':report()

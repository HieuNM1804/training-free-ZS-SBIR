from .role_tailword_report import np,d,p,sha,summary

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];parts=[]
    for name,k in [('b','W'),('n','N')]:
        o,v,t=[np.load(d/('role_'+name+s+'.npz')) for s in ['readnorm','readpath','entdonor']]
        assert o['code']==sha(p.with_name('role_breadnorm.py')) and o['dev']==str(int(k=='N'))
        assert o['ref']==v['ref']==t['ref']==sha(d/'native_support.npz') and o['ev']==r['ev'] and o['ck']==r['ck']
        z=o['a'].astype(float);assert np.isfinite(z).all() and z.shape==(4,14179,2)
        assert o['err'].max()<1e-5
        np.testing.assert_array_equal(z[[0,3]],v['a'][[0,3]]);np.testing.assert_array_equal(o['H'][0],t['H'])
        a,b,c,e=z[:,:,0];num=(c-a+e-b)/2;den=(b-a+e-c)/2
        np.testing.assert_allclose(num+den,e-a,atol=1.e-12)
        parts.append(np.stack([num,den,e+a-b-c,e-a]));H=o['H'];n=o['n']
        print(k,o['gpu'],'max err',o['err'].max(),'AP and P100',np.round(z.mean(1)*100,6))
        print('avg entropy',H.mean(1),'mean absolute change',abs(H[3]-H[0]).mean())
        print('corr log normalization vs entropy matching scale',np.corrcoef(np.log(n[:,0]/n[:,1]),np.log(t['scale'].ravel()))[0,1])
    for sys,V in zip(('W','Z','Z-W'),[*parts,parts[1]-parts[0]]):
        for label,x in zip(('numerator','denominator','interaction','total'),V):summary(y,sys+' '+label,x)

if __name__=='__main__':report()

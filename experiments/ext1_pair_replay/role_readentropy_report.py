from .role_tailword_report import np,d,p,sha,summary

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];parts=[]
    for name,k in [('b','W'),('n','N')]:
        o,v=[np.load(d/('role_'+name+s+'.npz')) for s in ['readentropy','readpath']]
        assert o['code']==sha(p.with_name('role_breadentropy.py')) and o['dev']==str(int(k=='N'))
        assert o['ref']==v['ref']==sha(d/'native_support.npz') and o['ev']==r['ev'] and o['ck']==r['ck']
        z=o['a'].astype(float);assert np.isfinite(z).all() and z.shape==(4,14179,2)
        assert o['err'].max()<1e-5
        print(k,o['gpu'],'max err',o['err'].max(),'AP P100',np.round(z.mean(1)*100,5))
        a,b,c,e=v['a'][:,:,0].astype(float);q,w,g,h=z[:,:,0]
        order=(b-a+e-c)/2
        entropy=(q-a+c-g+w-b+e-h)/4
        shape=(g-a+c-q+h-b+e-w)/4
        np.testing.assert_allclose(order+entropy+shape,e-a,atol=1.e-12)
        parts.append(np.stack([order,entropy,shape,entropy-shape,entropy-order,e-a]))
    for sys,V in zip(('W','Z','Z-W'),[*parts,parts[1]-parts[0]]):
        for label,x in zip(('order','entropy','shape','entropy-shape','entropy-order','all'),V):summary(y,sys+' '+label,x)

if __name__=='__main__':report()

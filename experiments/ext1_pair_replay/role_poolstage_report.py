from .role_tailword_report import np,d,p,sha,summary


def report():
    r=np.load(d/'native_support.npz');s=r['s'];g=r['g'];y=g[s];rows={}
    keys,inv,count=np.unique(s,return_inverse=True,return_counts=True);inv=inv.ravel()
    assert len(keys)==2500 and np.all(np.bincount(g[keys])==100)
    for k in 'BN':
        a=np.load(d/('role_'+k.lower()+'poolstage.npz'))
        assert a['code']==sha(p.with_name('role_bpoolstage.py')) and a['dev']==str(int(k=='N'))
        assert a['ref']==sha(d/'native_support.npz') and a['ev']==r['ev'] and a['ck']==r['ck']
        z=a['a'];assert z.shape==(2,14179,6) and np.isfinite(z).all()
        np.testing.assert_array_equal(z[1,:,:2],r[k][:,:2]);np.testing.assert_array_equal(z[1,:,:3],np.load(d/('role_'+k.lower()+'rankmap.npz'))['a'][3])
        if 'V' in rows: np.testing.assert_array_equal(rows['V'],z[0])
        rows['V'],rows[k]=z
    for k,f in [('W','b'),('N','n')]:
        x=np.load(d/('role_'+f+'sourcenull.npz'))['a'][0]
        if k=='N':np.testing.assert_array_equal(x,rows[k])
        rows[k]=x
    for k,x in rows.items():
        x[:,5]=x[:,2]-x[:,4]; print('query',k,np.round(100*x.mean(0),5))
    for mode in ('query','source'):
        if mode=='source':
            y=g[keys]
            rows={k:np.column_stack([np.bincount(inv,weights=h)/count for h in x.T]) for k,x in rows.items()}
            for k,x in rows.items():print('source',k,np.round(100*x.mean(0),5))
        for k,l in [('B','V'),('N','V'),('B','N'),('B','W'),('N','W')]:
            for j,label in [(0,'AP'),(2,'raw'),(3,'99'),(4,'pool'),(5,'excess')]:summary(y,mode+' '+k+'-'+l+' '+label,rows[k][:,j]-rows[l][:,j])

if __name__=='__main__':report()

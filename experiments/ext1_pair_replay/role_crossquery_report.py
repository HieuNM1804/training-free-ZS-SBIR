from .role_gaprun_report import np,p,sha,d,summary

def report():
    r=np.load(d/'native_support.npz');src=r['s'];keep=np.bincount(src)[src]>1;y=r['g'][src][keep]
    for j,k in enumerate('bn'):
        a=np.load(d/('role_'+k+'crossquery.npz'));m=a['a'];ref=np.load(d/('role_'+k+'querygap.npz'))['a']
        assert a['code']==sha(p.with_name('role_bcrossquery.py')) and a['dev']==str(j)
        assert a['ref']==sha(d/'native_support.npz') and a['ev']==r['ev'] and a['ck']==r['ck']
        assert m.shape==(3,14179,14) and np.isfinite(m).all() and (m>=0).all()
        np.testing.assert_array_equal(m[:,:,:2],ref[:,:,:2]);L=1-m[:,keep,0]
        z=m[:,:,2:].reshape(3,14179,2,3,2)
        for i in range(3):np.testing.assert_array_equal(z[i,:,:,i,:].reshape(-1,4),ref[i,:,2:])
        print(k,'rows focal cols other')
        P,C=z[:,keep].mean(2).transpose(3,0,2,1)
        for nm,x in [('redraw',P),('class',C),('redraw-class',P-C)]:
            print(nm,np.round(100*x.mean(2)/L.mean(1)[:,None],4))
            for i,key in enumerate(['attn','MLP']):
                u=i+1
                f=.5*(x[i,i]-x[u,i]+x[i,u]-x[u,u]);v=.5*(x[i,i]-x[i,u]+x[u,i]-x[u,u]);np.testing.assert_allclose(f+v,x[i,i]-x[u,u],atol=1e-9)
                summary(y,key+' focal',f);summary(y,key+' other',v)
                summary(y,key+' fixed final',x[2,i]-x[2,u])
if __name__=='__main__':report()

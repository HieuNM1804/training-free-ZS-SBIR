from .role_seven_report import np,p,d,sha,summary,partition

def report():
    r=np.load(d/'native_support.npz');src=r['s'];all_y=r['g'][src];keep=np.bincount(src)[src]>1;y=all_y[keep]
    g=(np.unique(y)[:,None]==y)*1.;h=np.random.default_rng(42).integers(25,size=(5000,25))
    def ci(x,w):
        z=g@np.stack([x,w],1);b=z[h].sum(1)
        return np.round(100*np.array([x.sum()/w.sum(),*np.quantile(b[:,0]/b[:,1],[.025,.975])]),5)
    for j,k in enumerate('bn'):
        f=np.load(d/('role_'+k+'swapvis.npz'));m=f['a'];assert f['code']==sha(p.with_name('role_bswapvis.py'))
        assert f['ref']==sha(d/'native_support.npz') and f['ck']==r['ck'] and f['ev']==r['ev'] and f['dev']==str(j)
        assert m.shape==(14179,28) and np.isfinite(m).all() and (m>=0).all()
        old=np.load(d/('role_'+k+'seven.npz'))['a'];np.testing.assert_array_equal(m[:,14:],old[:,128:142])
        L,S,V,C,E=partition(old[:,:128]);s=m[:,:14].reshape(-1,2,7);truth=np.stack([S,V,C],1)
        err=s[:,:,:3].mean(0)-truth.mean(0);print(k,'errors pp',np.round(err*100,5));assert abs(err).max()<.001
        for label,a in [('main',s.mean(1)),('first',s[:,0]),('second',s[:,1])]:
            v=a[keep];w=v[:,0];xs=[]
            for key,i,b in [('original',1,2),('redraw',3,5),('class',4,6)]:
                X=v[:,b]-v[:,i]*np.divide(w,L[keep],out=np.zeros_like(w),where=L[keep]>0);xs.append(X)
                print(label,key,'rate',ci(v[:,b],w),'excess',ci(X,w))
            if label=='main':
                for nm,den in [('source',np.bincount(src)[src][keep]),('class',np.bincount(y)[y])]:
                    print('equal weight',nm,'focal redraw class',np.round(100*np.array([(v[:,c]/den).sum() for c in (2,5,6)])/(w/den).sum(),4))
                    print('drawing minus source',ci((xs[0]-2*xs[1]+xs[2])/den,w/den))
                per=(g@(xs[0]-2*xs[1]+xs[2]))/(g@w)
                print('class contrast min median max',100*np.quantile(per,[0,.5,1]))
                for key,x in [('drawing',xs[0]-xs[1]),('source',xs[1]-xs[2]),('class',xs[2]),('contrast',xs[0]-2*xs[1]+xs[2])]:
                    summary(y,key,x);print('pp',ci(x,w))
if __name__=='__main__':report()

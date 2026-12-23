from .role_gaprun_report import np,p,sha,d,summary

def measure(tag):
    import json
    print('visual mode',tag)
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];s=r['s'];ids=np.unique(y)
    base=d.parent/'ext1-visual-error-audit/results'
    old=np.load(base/(tag+'.npz'))
    meta=json.loads((base/(tag+'.json')).read_bytes())
    assert meta['seen']==(4096 if tag=='recorded' else 0) and meta['split']=='sketchy_1'
    np.testing.assert_array_equal(old['class_id'],y);np.testing.assert_array_equal(old['source_id'],s)
    np.testing.assert_array_equal(old['photo_class'],r['g'])
    v=1-old['ap_p'][:,0].astype(float);assert tag!='recorded' or abs(v.mean()-.3061091483)<1e-8
    print('fixed prefix',100*(1-v.mean()))
    assert sha(base/(tag+'.npz'))==meta['sha256']
    comp=old['loss'].sum(1);np.testing.assert_allclose(comp.sum(1),v,atol=1e-6)
    print('mean cost',comp.mean(0)*100)
    for j,k in enumerate('bn'):
        f=np.load(d/('role_'+k+'timeanchor.npz'));m=f['a'];assert f['code']==sha(p.with_name('role_btimeanchor.py'))
        assert f['ref']==sha(d/'native_support.npz') and f['ck']==r['ck'] and f['ev']==r['ev']
        z=m[:,64:128]*((np.arange(64)&2)>0);loss=z.sum(1);np.testing.assert_allclose(loss,1-r['BN'[j]][:,0],atol=1e-6)
        common=z[:,63]
        for name,group in [('class',y),('source',s)]:
            # Adjacent queries in baseline AP per group, all adjacent pairs.
            ix=np.lexsort((np.arange(len(y)),loss,group));a,b=ix[:-1],ix[1:]
            take=(group[a]==group[b])&(common[a]!=common[b]);a=a[take];b=b[take]
            sign=np.sign(common[b]-common[a]);print(k,name,len(a),'abs AP gap',100*np.mean(abs(loss[a]-loss[b])))
            if name=='source':
                pick=np.lexsort((loss[b]-loss[a],s[a]));u=pick[np.r_[True,np.diff(s[a][pick])!=0]]
                a,b,sign=a[u],b[u],sign[u]
            X=sign[:,None]*(comp[b]-comp[a]);np.testing.assert_allclose(X.sum(1),sign*(v[b]-v[a]),atol=2e-6)
            for label,values in zip(meta['groups'],X.T):summary(y[a],label,values)
            summary(y[a],'photo correct',X[:,1]+X[:,2]);summary(y[a],'redraw correct',X[:,2]+X[:,3]);summary(y[a],'redraw wrong',X[:,0]+X[:,1])
            summary(y[a],'redraw correct minus wrong',X[:,2]+X[:,3]-X[:,0]-X[:,1])
            summary(y[a],'total',X.sum(1))
            den=comp[:,2];cost=comp.sum(1)
            for unit,grp in [('class',y),('source',s)]:
                num=np.bincount(grp,den);vol=np.bincount(grp,cost)
                share=np.divide(num,vol,out=np.zeros_like(num),where=vol>0)
                residual=den-share[grp]*cost
                summary(y[a],unit+' mix excess',sign*(residual[b]-residual[a]))
            frac=np.divide(den,cost,out=np.zeros_like(den),where=cost>0)
            summary(y[a],'within-query proportion difference',sign*(frac[b]-frac[a]))
def report():measure('zero')
if __name__=='__main__':report()

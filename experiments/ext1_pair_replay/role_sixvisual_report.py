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
            for nm,x in [('base loss',loss),('six loss',common),('visual loss',v)]:summary(y[a],nm,sign*(x[b]-x[a]))
            opposite=sign<0
            summary(y[a[opposite]],'visual loss if base improves', (v[a]-v[b])[opposite])
            if name=='source':
                # Per source, use the closest pair in baseline AP. No cutoff.
                pick=np.lexsort((loss[b]-loss[a],s[a]));u=pick[np.r_[True,np.diff(s[a][pick])!=0]]
                for nm,x in [('base',loss),('six',common),('visual',v)]:summary(y[a[u]],'closest '+nm,(sign*(x[b]-x[a]))[u])
def report():
    for tag in ('zero','recorded'):measure(tag)
if __name__=='__main__':report()

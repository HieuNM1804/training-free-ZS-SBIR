from .role_readspread_report import p,d,sha,np,W

def main():
    r=np.load(d/'native_support.npz');g=r['g'];y=g[r['s']];n=np.bincount(y)
    assert n.sum()==14179 and len(g)==17100
    def ci(label,x):
        z=100*(W@np.bincount(y,weights=x))/(W@n)
        print(label,'%.6f [%.6f,%.6f]'%(z[0],*np.quantile(z[1:],[.025,.975])),(np.bincount(y,weights=x)>0).sum())
    for i,k in enumerate('bn'):
        stem='role_'+k+'cycle';f=d/(stem+'mass.npz');v=np.load(f);wf=d/(stem+'word.npz');b=np.load(wf)
        assert v['code']==sha(p.with_name(stem+'mass.py')) and v['word']==sha(wf) and v['ref']==sha(d/'native_support.npz')
        assert v['dev']==str(i) and v['ck']==r['ck']
        x=v['ap'];z=v['z'];assert x.shape==(14179,4) and z.shape==(17100,) and x.min()>0 and x.max()<=1 and z.min()>0
        print(stem,sha(f),'photo Z',np.quantile(z,[0,.1,.5,.9,1]))
        other=d/(stem+'eval.npz');v2=np.load(other)
        assert v2['code']==sha(p.with_name(stem+'eval.py')) and v2['word']==sha(wf) and v2['ref']==v['ref']
        assert v2['dev']==str(i) and v2['ck']==r['ck'] and v2['ev']==r['ev']
        official=v2['values'].astype(float)
        assert official.shape==(14179,4,4) and official.min()>=0 and official.max()<=1.000001
        print('official',sha(other),100*official.mean(0),'FP64 vs evaluator MAE',abs(x-official[:,:,0]).mean(0))
        x=official[:,:,0]
        for j,col in enumerate([0,3]):
            e=x[:,col]-b['WN'[i]+str(j)][:,0];print('replay',j,abs(e).max(),abs(e).mean(),e.mean());assert np.array_equal(official[:,col,:],b['WN'[i]+str(j)])
        a,m,h,c=x.T
        for l,s in zip('AMHC',x.T):ci(l,s)
        t=(m-a+c-h)/2;u=(h-a+c-m)/2
        np.testing.assert_allclose(t+u,c-a,atol=1e-14,rtol=0)
        for l,s in [('M-A',m-a),('H-A',h-a),('C-M',c-m),('C-H',c-h),('C-A',c-a),('interaction',c-m-h+a),('numerator',t),('denominator',u)]:ci(l,s)
        ci('opposite',((m-a)*(c-m)<0).astype(float));ci('both-win',((m>a)&(h>a)).astype(float))
if __name__=='__main__':main()

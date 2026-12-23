from .role_tailword_report import np,d,p,sha,summary
from itertools import product


def tied():
    count=0
    for scores in product(range(3),repeat=6):
        x=np.array(scores);a=np.sort(x);v=x[:3]
        mid=(np.searchsorted(a,v)+np.searchsorted(a,v,side='right')-1)/10
        direct=[np.mean([float(x[i]>x[j])+.5*(x[i]==x[j]) for j in range(6) if j!=i]) for i in range(3)]
        np.testing.assert_allclose(mid,direct,atol=1e-12);count+=1
    print('all midrank checks',count)


def report():
    tied();r=np.load(d/'native_support.npz');y=r['g'][r['s']];stored=[]
    for k,token in [('b','W'),('n','N')]:
        a,b=[np.load(d/('role_'+k+u+'.npz')) for u in ('sourcenull','entsource')]
        assert a['code']==sha(p.with_name('role_bsourcenull.py')) and a['dev']==str(int(k=='n'))
        assert a['ref']==b['ref']==sha(d/'native_support.npz') and a['ev']==r['ev'] and a['ck']==r['ck']
        z=a['a'].astype(float);assert z.shape==(5,14179,6) and np.isfinite(z).all()
        np.testing.assert_array_equal(z[:,:,:4],b['a'][:,:,:4]);np.testing.assert_array_equal(z[0,:,:2],r[token][:,:2])
        np.testing.assert_allclose(z[:,:,2]+99*z[:,:,5],100*z[:,:,4],atol=1.e-10,rtol=0)
        raw=z[:,:,2];null=z[:,:,4];paired=raw-null
        print(token,a['gpu'],'AP P100 all drawn null leave-one',np.round(z.mean(1)*100,6))
        summary(y,'source pool above chance',null[0]-.5);summary(y,'source beyond pool',paired[0])
        for j,label in enumerate(['individual','common','permuted','norm'],1):
            summary(y,label+' delta null',null[j]-null[0]);summary(y,label+' delta beyond',paired[j]-paired[0])
        stored.append(np.stack([raw[0],null[0],paired[0]]))
    for name,x in zip(('raw','null','beyond'),stored[1]-stored[0]):summary(y,'Z-W '+name,x)

if __name__=='__main__':report()

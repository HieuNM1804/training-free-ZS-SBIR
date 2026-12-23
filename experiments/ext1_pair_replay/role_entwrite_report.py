from .role_tailword_report import np,d,p,sha,summary

def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']]
    for k,token in [('b','W'),('n','N')]:
        o,v,h=[np.load(d/('role_'+k+z+'.npz')) for z in ('entwrite','readpath','readnorm')]
        assert o['code']==sha(p.with_name('role_bentwrite.py')) and o['dev']==str(int(k=='n'))
        assert o['ref']==v['ref']==sha(d/'native_support.npz') and o['ev']==r['ev'] and o['ck']==r['ck']
        z=o['a'].astype(float);assert z.shape==(6,14179,2) and np.isfinite(z).all()
        np.testing.assert_array_equal(z[[0,5]],v['a'][[0,3]])
        e=o['ent'];np.testing.assert_allclose(e[[0,5]],h['H'][[0,3]],rtol=0,atol=1e-6)
        print(token,o['gpu'],np.round(z.mean(1)*100,6));x,*_,u=z[:,:,0];effects=[]
        for j,name in enumerate(['local','uniform']):
            a,b=z[2*j+1:2*j+3,:,0];c=o['scale'][:,j];s=(a-x+u-b)/2;res=(b-x+u-a)/2
            np.testing.assert_allclose(s+res,u-x,atol=1.e-10)
            print(name,'reversed',sum(c<-1),'c',np.round(np.quantile(c,[0,.25,.5,.75,1]),4),'entropy corr',np.corrcoef(e[5]-e[0],e[1+2*j]-e[0])[0,1]);effects.append(s)
            for lbl,vec in [('scale',s),('rest',res),('scale-rest',s-res),('rest-final',b-u),('rest P100-final',z[2*j+2,:,1]-z[5,:,1])]:summary(y,name+' '+lbl,vec)
        summary(y,'local-uniform',effects[0]-effects[1])

if __name__=='__main__':report()

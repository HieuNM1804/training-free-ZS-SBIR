from .role_readspread_report import p,d,sha,np,W

def main():
    r=np.load(d/'native_support.npz');g=r['g'];s=r['s'];y=g[s];n=np.bincount(y);G=np.bincount(g);V=[]
    def ci(label,z):print(label,'%.6f [%.6f, %.6f]'%(z[0],*np.quantile(z[1:],[.025,.975])))
    def center(x,h):return x-(np.bincount(h,weights=x)/np.bincount(h))[h]
    def corr(label,a,b,h):
        a,b=center(a,h),center(b,h)
        def avg(x):return W@(n*np.bincount(h,weights=x)/np.bincount(h))
        ci(label,avg(a*b)/np.sqrt(avg(a*a)*avg(b*b)))
    def total(x):return W@np.bincount(y,weights=x)
    def src(x):return np.bincount(s,weights=x)[s]/np.bincount(s)[s]
    for i,l in enumerate('bn'):
        name='role_'+l+'lossfield';f=d/(name+'.npz');v=np.load(f);V.append(v);a=v['stats']
        assert v['code']==sha(p.with_name(name+'.py')) and v['ev']==r['ev'] and v['dev']==str(i) and v['base']==sha(d/'native_support.npz')
        assert v['err']<1e-5 and v['mae']<1e-7 and np.allclose(a[:,1],a[:,2:].sum(1))
        print(name,sha(f),v['err'],v['mae'])
        assert np.max(abs(a[:,0][y]+v['Q'][0]+r['BN'[i]][:,0]-1))<1e-5
        for j in (2,3,4):ci(j,100*(W@(a[:,j]*n))/(W@(a[:,1]*n)))
        for h,k in [(y,'Q'),(g,'G')]:corr(k,v[k][1],v[k][2],h)
        x=v['Q'][0];ci('within source',100*total((x-src(x))**2)/total(x*x))
        m=np.bincount(s)[s]-1;print('no peer',(m==0).sum())
        other=(np.bincount(s,weights=x)[s]-x)/np.maximum(1,m)
        ci('other same source covariance ratio',total(x*other)/total(x*x*(m>0)))
    for h,k in [(y,'Q'),(g,'G')]:
        for i in (1,2):corr('cross '+k,V[0][k][i],V[1][k][3-i],h)
    x,z=[v['Q'][0] for v in V];corr('cross residual',x-src(x),z-src(z),y)
if __name__=='__main__':main()

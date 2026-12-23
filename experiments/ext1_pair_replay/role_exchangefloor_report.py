from .role_renew_report import read,np,d

def report():
    y,B,W,Z,_=read();ids=np.unique(y);g=(ids[:,None]==y)*1.
    draw=np.random.default_rng(42).integers(25,size=(5000,25))
    def pool(x):
        v=g@x
        return np.concatenate([v.sum(0,keepdims=True),v[draw].sum(1)])
    def show(n,x):print(n,np.round([x[0],*np.quantile(x[1:],[.025,.975])],5))
    for k in 'bn':
        m=np.load(d/('role_'+k+'renew.npz'))['a'];N,u,v,a,b,fu,fv,eu,ev=m.T[:9]
        w=pool(np.ones_like(u));print(k,'fallback',sum(v==0),sum(v==N))
        observed=pool(a-u+v-b)/w;show('contraction',observed)
        for mode in ['global','class','query']:
            def expect(S,T,X):
                if mode=='global':return pool(S)/pool(T)*pool(X)
                c=g.T@((g@S)/(g@T))
                if mode=='query':c=np.divide(S,T,out=c,where=T>0)
                return pool(c*X)
            F=(expect(fv,v,u)-pool(fu))/w;E=(pool(eu)-expect(ev,N-v,N-u))/w
            pred=(expect(fv,v,v-u)+expect(ev,N-v,v-u))/w
            np.testing.assert_allclose(F+E+pred,observed,atol=1e-8)
            print(mode)
            for label,x in [('expected',pred),('fixed error',F),('new error',E),('excess',F+E)]:show(label,x)
if __name__=='__main__':report()

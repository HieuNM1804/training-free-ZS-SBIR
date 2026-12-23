from .role_readspread_report import p,d,sha,np,W

def main():
    r=np.load(d/'native_support.npz');s=r['s'];g=r['g'];y=g[s];n=np.bincount(y);V=[]
    def report(label,x):
        z=100*x;print(label,'%.5f [%.5f, %.5f]'%(z[0],*np.quantile(z[1:],[.025,.975])))
    for i,l in enumerate('bn'):
        name='role_'+l+'mated';f=d/(name+'.npz');v=np.load(f);V.append(v);k='BN'[i];other='NB'[i]
        assert v['code']==sha(p.with_name(name+'.py')) and v['dev']==str(i) and v['base']==sha(d/'native_support.npz')
        assert np.array_equal(s[v['pick']],np.unique(s)) and (np.bincount(y[v['pick']])==100).all()
        print(name,sha(f),v['x'],v['y']);hard=np.zeros(len(y),bool)
        for j,m in enumerate(n):
            u=np.where(y==j)[0];hard[u[r[other][u,0].argsort(kind='stable')[:m//4]]]=True
        def avg(x,h):return (W@np.bincount(y,weights=h*x))/(W@np.bincount(y,weights=h))
        print('hard count',hard.sum())
        for a in ('V20','V22','V23','V24',k+'24'):
            if a.startswith('V'):assert np.array_equal(V[0][a],v[a])
            x,z=v[a].astype(float).T;assert np.isfinite(x+z).all()
            for h in (np.ones(len(y),bool),hard,~hard):print(a,'%.4f %.4f'%(100*x[h].mean(),100*z[h].mean()),end=' ')
            report('interaction',avg(x-z,hard)-avg(x-z,~hard));report('all diff',avg(x-z,np.ones(len(y),bool)))
        for a,b in [('V23','V22'),('V24','V23')]:
            for j in range(2):report((a,b,j),avg(v[a][:,j]-v[b][:,j],np.ones(len(y),bool)))
if __name__=='__main__':main()

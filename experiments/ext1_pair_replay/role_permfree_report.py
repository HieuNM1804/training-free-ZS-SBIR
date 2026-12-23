"""Assess many-to-one and tie sensitivity on matched B1 and W0 tables."""
from .role_permgallery_report import ap_binary,np,r,d,y,sha,p,linear_sum_assignment

def report():
    atom=np.load(d/'role_b1atoms.npz');g=r['g'];s=r['s'];ids=np.unique(s)
    assert atom['ref']==sha(d/'native_support.npz') and atom['code']==sha(p.with_name('role_b1atoms.py'))
    W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[.04]*25,5000)])
    def ci(t):
        b=100*(W@np.bincount(y,weights=t))/(W@np.bincount(y))
        return np.round([b[0],*np.quantile(b[1:],[.025,.975])],5)
    for k,j in [('B',0),('W',3)]:
        v=np.load(d/'role_bleader.npz')[k+'id'][:,0].astype(int)
        q=(r['Wqt'] if j else np.load(d/'role_bsignmap.npz')['idx'][:,0]).astype(int)
        x=atom['atoms'][j,:,:,0].astype(float)
        assert (np.bincount(y*601+q,minlength=25*601).reshape(25,601)==atom['counts'][j]).all()
        a=np.bincount(g*601+v,minlength=601*25).reshape(25,-1);T=ap_binary(a,a.sum(1,keepdims=True),len(g))
        rows=[]
        for seed in range(42,92):
            rng=np.random.default_rng(seed);half=np.isin(s,np.concatenate([rng.permutation(ids[g[ids]==i])[:50] for i in range(25)]))
            z=np.full((2,3,len(y)),np.nan);seen=np.zeros(len(y),bool)
            for use in [half,~half]:
                c=np.bincount((q*25+y)[use],minlength=601*25).reshape(601,25)
                u=q[~use];n=c.sum(1);seen[~use]=n[u]>0
                for i,A in enumerate([T,x]):
                    M=c@A;perm=linear_sum_assignment(M,maximize=True)[1]
                    z[i,0,~use]=x[y[~use],perm[u]]
                    ties=M>=M.max(1,keepdims=True)-1e-12*n[:,None];ties[n==0]=np.eye(601,dtype=bool)[n==0]
                    choice=M.argmax(1);choice[n==0]=np.flatnonzero(n==0)
                    z[i,1,~use]=x[y[~use],choice[u]]
                    z[i,2,~use]=np.where(ties[u],x[y[~use]],(-2 if i==0 else 2)).max(1) if i==0 else np.where(ties[u],x[y[~use]],2).min(1)
            assert np.isfinite(z).all() and ((z>=0)&(z<=1.000001)).all()
            diff=z[1]-z[0];assert (diff[2]<=diff[1]+1e-12).all()
            rows.append(diff.mean(1))
            if seed==42:
                print(k,'single',ci(x[y,q]),'support',seen.sum())
                for l,nm in enumerate(('bijection','free','conservative')):
                    print(nm,'binary actual',np.round(z[:,l].mean(1)*100,5),'gap',ci(diff[l]))
        print('50 splits min med max',np.round(100*np.quantile(rows,[0,.5,1],axis=0),5))
        print('positive splits',np.sum(np.asarray(rows)>0,axis=0))

if __name__=='__main__':report()

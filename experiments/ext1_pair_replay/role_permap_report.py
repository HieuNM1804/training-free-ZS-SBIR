"""Offline, label-assisted test of contrast as a proxy for retrieval AP."""
from .role_codeperm_report import codes,upper,linear_sum_assignment,contrast
from .role_leader_report import d,p,sha,np,r,y


def report():
    a=np.load(d/'role_b1atoms.npz');x=a['atoms'][0,:,:,0].astype(float)
    assert a['ref']==sha(d/'native_support.npz') and a['code']==sha(p.with_name('role_b1atoms.py'))
    q,g,Y=codes('b',1);t=np.load(d/'role_bsignmap.npz')['idx'][:,0].astype(int)
    ids,src=np.unique(r['s'],return_inverse=True);src=src.ravel();assert np.array_equal(Y[src],y)
    full=r['B'][:,0].astype(float);head=x[y,t];assert np.max(abs(head-np.load(d/'role_baxis.npz')['data'][:,4]))<2e-5
    rng=np.random.default_rng(42);h=np.concatenate([rng.permutation(np.flatnonzero(Y==j))[:50] for j in range(25)])
    l=np.setdiff1d(np.arange(len(Y)),h);allidx=np.arange(len(Y));w=np.full((1,25),.04)
    W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[.04]*25,5000)])
    def ci(v):
        z=100*(W@np.bincount(y,weights=v))/(W@np.bincount(y))
        return np.round([z[0],*np.quantile(z[1:],[.025,.975])],5)
    print('head full',head.mean()*100,full.mean()*100)
    for name,folds in [('same',[(allidx,allidx)]),('cross',[(h,l),(l,h)])]:
        score=np.full((2,len(y)),np.nan);ok=np.zeros(len(y),bool);gap=[]
        for train,test in folds:
            m=np.isin(src,train);v=np.isin(src,test);c=np.bincount(t[m]*25+y[m],minlength=601*25).reshape(601,25)
            ok[v]=c.sum(1)[t[v]]>0;pa=linear_sum_assignment(c@x,maximize=True)[1];pc=upper(q[train],g[train],Y[train])
            gap.append([contrast(q[test],g[test][:,u],Y[test],w)[0]-contrast(q[test],g[test],Y[test],w)[0] for u in [pc,pa]])
            for j,u in enumerate([pc,pa]):score[j,v]=x[y[v],u[t[v]]]
        assert np.isfinite(score).all();print(name,ok.sum(),'contrast gain',np.round(100*np.mean(gap,0),5))
        for k,s in zip(('QG','AP'),score):
            print(k,'map',ci(s),'vs one',ci(s-head),'vs full',ci(s-full),'present contribution',ci((s-head)*ok))
        print('AP vs QG',ci(score[1]-score[0]))

if __name__=='__main__':report()

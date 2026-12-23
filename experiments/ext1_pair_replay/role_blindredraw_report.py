from .role_readspread_report import p,d,np,sha,W

def main():
    r=np.load(d/'native_support.npz');s=r['s'];y=r['g'][s];idx=np.arange(len(s));n=np.bincount(s);use=np.flatnonzero(n>1);c=r['g'][use]
    assert len(use)==2499
    def ci(tag,x):
        u=np.bincount(c,weights=x);b=np.bincount(c);v=100*(W@u)/(W@b);a=100*(u.sum()-u)/(b.sum()-b)
        print(tag,np.round([v[0],*np.quantile(v[1:],[.025,.975]),a.min(),a.max()],4),sum(u>0))
    for k in 'BWN':
        stem='role_'+('n' if k=='N' else 'b');a=np.load(d/(stem+'blindrel.npz'));b=np.load(d/(stem+'onepanel.npz'))
        assert a['ref']==b['ref']==sha(d/'native_support.npz');print(k);stat=[]
        for seed in (43,44):
            z=k+str(seed);g=a[z][:,:,0].argmax(1);L=b[z][:,0,None]-b[z][:,1:17];q=np.eye(16)[g];m=L[idx,g]
            def acc(t,x):
                A=np.zeros((t.max()+1,16));np.add.at(A,t,x);return A[t]
            def agg(x):return np.bincount(s,weights=x)[use]/n[use]
            within=acc(s,q);diff=acc(y,q)-within
            local=(within-q)/(n[s,None]-1).clip(1);cls=diff/diff.sum(1,keepdims=True)
            h=[]
            for name,F in [('local',local),('class',cls)]:
                for tag,x in [('net',L),('benefit',L.clip(0)),('harm',(-L).clip(0)),('rank',((L[:,None,:]<L[:,:,None]).sum(2)/15)),('best',1.*(L==L.max(1,keepdims=True)))]:
                    h.append((name+' '+tag,agg(x[idx,g]-(F*x).sum(1))))
                h.append((name+' agreement',agg(F[idx,g])))
            stat.append(h)
        for (tag,u),(t,v) in zip(*stat):
            assert tag==t;ci(tag,(u+v)/2)
            if 'net' in tag:ci(tag+'43',u);ci(tag+'44',v)
if __name__=='__main__':main()

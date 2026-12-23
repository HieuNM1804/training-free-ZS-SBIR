from .role_leader_report import d,p,sha,np,r,y,ci

def run(h):
    k='n' if h=='N' else 'b';a=np.load(d/f'role_{k}offset.npz');g=r['g']
    assert a['code']==sha(p.with_name('role_boffset.py')) and a['ref']==sha(d/'native_support.npz')
    q=a[h+'q'][:,:3].astype(int);z=a[h+'g'][:,:3].astype(int);count=np.bincount(g)[y]
    n=32875 if h=='N' else 601
    def calc(i,j):
        tab=np.zeros((25,n),int);np.add.at(tab,(g,z[:,j]),1)
        u=tab[y,q[:,i]];v=tab.sum(0)[q[:,i]]-u
        assert np.all((u>=0)&(u<=count)&(v>=0)&(v<=len(g)-count))
        return np.stack([u/count,v/(len(g)-count)])
    print(h,'same class, different class in percent')
    X=np.stack([calc(i,j) for i,j in [(0,0),(1,0),(0,1),(1,1),(2,2)]])
    print(np.round(100*X.mean(2),6))
    for i in range(2):
        A,Q,G,F,C=X[:,i];ci('full minus none',F,A);ci('full minus q',F,Q);ci('full minus g',F,G);ci('interaction',F-Q,G-A)
if __name__=='__main__':
    for h in 'BWN':run(h)

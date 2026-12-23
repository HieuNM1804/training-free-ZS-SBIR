"""Label-assisted upper bounds for any fixed preference per unordered pair."""
from .role_recipient_report import cases,np,W,p,d,sha


def bound(tag,D,A,n):
    idx=(W@n)>0;w=W[idx]/(W[idx]@n)[:,None]
    u=w@A;v=np.empty(len(w))
    for l in range(0,len(w),40):
        z=w[l:l+40]@D
        v[l:l+len(z)]=np.abs(z,out=z).sum(1)
    assert np.all(u+1.e-10>=v) and np.all(u>0)
    print(tag,'groups',D.shape[1])
    for label,x in [('U',u),('V',v),('gap',u-v),('ratio',v/u)]:
        print(label,np.round(np.r_[x[0],np.quantile(x[1:],[.025,.975])]*100,5))


def observations():
    f=np.load(d/'role_b1atoms.npz');assert f['code']==sha(p.with_name('role_b1atoms.py'))
    assert f['ref']==sha(d/'native_support.npz')
    i,j=np.triu_indices(601,1);assert len(i)==180300
    for k in [0,3]:
        X=f['atoms'][k,:,:,0].astype(float);P=f['masses'][k].astype(float);P/=P.sum(1,keepdims=True)
        D=(X[:,i]-X[:,j])*.5
        for nm,w in [('uniform',1./len(i)),('posterior',2*P[:,i]*P[:,j])]:
            a=np.ascontiguousarray(w*D)
            yield (('B1' if k==0 else 'W0')+' '+nm,a,abs(a).sum(1),np.ones(25),D)
    for k,tol,s,g,q,t,x,name,i,j,_ in cases():
        if tol!=1.e-4:continue
        Q,h,m=np.unique(q[i],return_inverse=True,return_counts=True)
        U,l,b=np.unique(s[Q],return_inverse=True,return_counts=True)
        pair=np.unique(np.stack([name[i],name[j]],1),axis=0,return_inverse=True)[1].ravel()
        c=g[s[q[i]]];h=h.ravel();l=l.ravel();w=1./(m[h]*b[l[h]])
        diff=(t[i,1]-t[j,1])*.5*w
        a=np.zeros((25,pair.max()+1));np.add.at(a,(c,pair),diff)
        n=np.bincount(g[U],minlength=25);assert np.allclose(n,np.bincount(c,weights=w,minlength=25))
        yield (k+' same sketch',a,np.bincount(c,weights=abs(diff),minlength=25),n,None)

def report():
    for tag,D,A,n,_ in observations():bound(tag,D,A,n)

if __name__=='__main__':report()

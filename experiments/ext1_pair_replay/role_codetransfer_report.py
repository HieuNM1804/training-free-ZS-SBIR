"""Contrast decomposition, equal weight per source, offline labels only."""
from .role_leader_report import d,p,sha,np,r
from scipy.sparse import csr_matrix

def codes(k,width):
    h=k.upper();s=r['s'];ids,ind,n=np.unique(s,return_inverse=True,return_counts=True);ind=ind.reshape(-1)
    y=r['g'][ids];assert len(s)==14179 and (np.bincount(y)==100).all()
    a=np.load(d/f'role_{k}signmap.npz');b=np.load(d/f'role_{k}leader.npz');q=a['idx'];g=b[h+'id'][ids]
    for v,file in [(a,'role_bsignmap.py'),(b,'role_bleader.py')]:
        assert v['ref']==sha(d/'native_support.npz') and v['code']==sha(p.with_name(file))
    assert np.array_equal(a['met'][0],b[h+'S'][0]) and np.array_equal(r[h][:,:2],a['met'][0]);L=601 if k=='b' else 32875
    if k=='n':assert np.array_equal(q[:,0],r['Nqt']) and np.array_equal(g[:,0],r['Ngt'][ids])
    def onehot(Z):
        rows=np.arange(len(Z));assert (Z>=0).all() and (Z<L).all() and (Z[:,0]!=Z[:,1]).all()
        return csr_matrix((np.full(len(Z)*width,1./width),(np.repeat(rows,width),Z[:,:width].ravel())),(len(Z),L))
    Q=csr_matrix((1/n[ind],(ind,np.arange(len(ind)))),(len(ids),len(ind)))@onehot(q);G=onehot(g)
    assert np.allclose(Q.sum(1),1) and np.allclose(G.sum(1),1)
    return Q,G,y

def estimates(X,Y,y,W):
    C=csr_matrix((np.ones(len(y)),(y,np.arange(len(y)))),shape=(25,len(y)))
    mat=((C@X)@(C@Y).T).toarray()/10000
    selfval=np.bincount(y,np.asarray(X.multiply(Y).sum(1)).ravel())/100
    inside=(100*mat.diagonal()-selfval)/99
    np.fill_diagonal(mat,0.0);other=((W@mat)*W).sum(1)/(1-(W*W).sum(1))
    return W@inside-other,W@(selfval-inside)

def metrics(a,b,c):
    assert (a>0).all() and (b>0).all()
    return dict(QQ=a,GG=b,QG=c,asym=a-b,loss=(a+b)/2-c,scale=(np.sqrt(a)-np.sqrt(b))**2/2,orientation=np.sqrt(a*b)-c,relative=c/np.sqrt(a*b))

def swaptest(X,y,L):
    K=(X@X.T).tocoo();i,j=K.row,K.col
    val=.5*K.data*np.where(i==j,0,np.where(y[i]==y[j],1/(2500*99),-1/(2500*2400)))
    M=csr_matrix((val,(i,j)),shape=K.shape);M.eliminate_zeros();assert abs(M.sum()-L)<1e-10
    rng=np.random.default_rng(42);cut=0
    for start in range(0,5000,100):
        v=rng.choice([-1.,1.],size=(2500,100));cut+=(((M@v)*v).sum(0)>=L-1e-13).sum()
    return (cut+1)/5001

def report():
    W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[.04]*25,5000)])/25
    for k in 'bn':
        for width in [1,2]:
            Q,G,y=codes(k,width);a,_=estimates(Q,Q,y,W);b,_=estimates(G,G,y,W);c,t=estimates(Q,G,y,W)
            z=metrics(a,b,c);z['source']=t
            print(k,width,'swap p',round(swaptest(Q-G,y,z['loss'][0]),6))
            assert np.allclose(z['scale']+z['orientation'],z['loss'])
            perm=np.random.default_rng(42).permutation(G.shape[1]);P=G[:,perm]
            assert np.allclose(estimates(P,P,y,W)[0],b)
            z['perm']=estimates(Q,P,y,W)[0]
            for key,v in z.items():print(key,'%.5f [%.5f, %.5f]'%(v[0]*100,*np.quantile(v[1:]*100,[.025,.975])))
if __name__=='__main__':report()

from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'word_vote-plan.md')=='c81a300a18d5e2c1498e87149717bc32131f884a78830205f7769551cc91595e'
r=np.load(d/'word_vote.npz');z=np.load(d/'word_collision.npz');y=z['y'];h=r['hist'];loss=r['loss']
assert r['code']==sha(p.with_name('word_vote.py')) and r['ref']==sha(d/'word_collision.npz') and r['err']<1e-5
assert h.shape==(14179,2,4,3,3) and (h>=0).all() and (h.sum((2,3,4))==2048).all()
np.testing.assert_allclose(loss,z['cost'].sum(1),atol=1e-7)
print(sha(d/'word_vote.npz'),r['gpu'],r['err'])
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);n=np.bincount(y)
def show(key,x):
    a=np.bincount(y,weights=100*x);print(key,'%.6f [%.6f, %.6f] positive %d'%(a.sum()/n.sum(),*np.quantile((w@a)/(w@n),[.025,.975]),(a>0).sum()))
for key,H in [('all',h.sum(2)),('00',h[:,:,0])]:
    t=H*loss[:,None,None,None]/2048;v=t.mean(1);print(key,'by seed',100*t.mean(0))
    for label,x in [('both',v[:,2,2]),('head only',v[:,2,0]),('rest only',v[:,0,2]),('neither',v[:,0,0]),('tie',v.sum((1,2))-v[:,::2,::2].sum((1,2))),('both minus half',v[:,2,2]-.5*v.sum((1,2)))]:show(label,x)
    if key=='00':show('sampling error',v.sum((1,2))-z['flags'][:,0])

# For each query, one global change in the top-word mass can rescue only one sign.
# The two seeds independently estimate the costs, not independent queries.
for name,H in [('all',h.sum(2)),('00',h[:,:,0])]:
    M=H*loss[:,None,None,None]/2048
    X,Y=M[:,:,2,0],M[:,:,0,2]
    both=M[:,:,2,2];m=X.mean(1);k=Y.mean(1)
    print(name,'same-query conflict')
    show('observed both directions',((X>0)&(Y>0)).all(1).astype(float))
    show('opposed mass',np.minimum(m,k));show('shared and opposed',both.mean(1)+np.minimum(m,k))
    show('weaker minus half',both.mean(1)+np.minimum(m,k)-.5*M.sum((2,3)).mean(1))
    print('seed masses',100*np.minimum(X,Y).mean(0))
    # Independently select which side has less cost in one seed and measure in the other.
    test=np.where(X[:,::-1]<Y[:,::-1],X,Y).mean(1)
    show('split selection',test);show('selection gap',test-np.minimum(m,k))
    # Weighted probability of two independently drawn inversions requiring opposite moves.
    show('paired sign conflict', (X[:,0]*Y[:,1]+X[:,1]*Y[:,0])/loss**2)

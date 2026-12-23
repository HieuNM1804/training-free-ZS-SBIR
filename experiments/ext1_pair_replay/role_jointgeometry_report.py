"""Paired covariance decomposition. Conditions on the gallery and measure in each class."""
from pathlib import Path
from hashlib import sha256
import numpy as np

p = Path(__file__).resolve()
d = p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):
    return sha256(f.read_bytes()).hexdigest()

f = np.load(d/'role_jointgeometry.npz')
base = np.load(d/'role_posnull.npz')
other = np.load(d/'role_jointhead.npz')
for key,mod in [('code','role_jointgeometry'),('joint','role_jointhead'),('rad','radial')]:
    assert f[key] == sha(p.with_name(mod+'.py'))
for k in ['ck','sk','ph','ev']:
    assert f[k] == other[k] == base[k]
assert f['grams'].shape == (3,50,50) and f['stats'].shape == (3,25,5)
assert np.isfinite(f['grams']).all() and np.isfinite(f['stats']).all()
assert f['errors'].max()<1e-4 and f['stats'][:,:,-1].max()<1e-6
a,n = f['ap'],f['n']
ref = np.concatenate([base['a'][:1],other['a']])[:,0,:,0]
print(f['gpu'],sha(d/'role_jointgeometry.npz'),f['errors'],f['stats'][:,:,-1].max())
print('AP reproduction max class pp', 100*(np.abs(a[:,:3].T-ref)/n).max())
np.testing.assert_allclose(a[:,:3].T/n,ref/n,atol=1e-6,rtol=0)
np.testing.assert_allclose(a[:,1:2]-a[:,[2,0]],a[:,3:5]+a[:,5:7],atol=1e-9,rtol=0)
w = np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])/25
def ci(u):
    return '%.7f [%.7f,%.7f]'%(u[0],*np.quantile(u[1:],[.025,.975]))
for j,t in enumerate(['shared-independent','shared-R']):
    print(t,'positive and negative mAP',ci(100*(w@a[:,3+j])/(w@n)),ci(100*(w@a[:,5+j])/(w@n)),
          'query counts',a[:,[7+j,9+j]].sum(0))
def summarize(M,F,w):
    q,g,c = M[:25,:25],M[25:,25:],M[:25,25:]
    scalar = lambda m: ((w@m)*w).sum(1)
    center = lambda m: w@m.diagonal()-scalar(m)
    gap = scalar(q+g-c-c.T)
    A,B,C = map(center,[q,g,c])
    U,V,W,D = (w@F[:,:4]).T
    np.testing.assert_allclose(1-w@q.diagonal(),U+V,atol=2e-10,rtol=0)
    assert np.min([A,B,U,V,W])>0
    G = np.sqrt(A*B)
    raw = w@(q+g-c-c.T).diagonal()
    np.testing.assert_allclose(raw,gap+A+B-2*C,atol=1e-12,rtol=0)
    return dict(mean_gap2=gap, centered_gap2=A+B-2*C, raw_gap2=raw, sketch=A,photo=B,
                sketch_fraction=A/(1-scalar(q)),photo_fraction=B/(1-scalar(g)),
                contrast=C,scale=G,alignment=C/G, U=U,V=V,W=W,D=D,
                source=D/np.sqrt((U+V)*W), source_means=D/np.sqrt(U*W),
                redraw_factor=np.sqrt(U/(U+V)))
def direct_check():
    rng = np.random.default_rng(42)
    for _ in range(12):
        unit = lambda x:x/np.linalg.norm(x,axis=-1,keepdims=True)
        sketches = unit(rng.standard_normal((25,6,3,11)))
        photos = unit(rng.standard_normal((25,10,11)))
        src = photos[:,:6]
        a = sketches.mean(2)
        Q,P = a.mean(1),photos.mean(1)
        v = src-src.mean(1,keepdims=True)
        U = ((a-Q[:,None])**2).sum(-1).mean(1)
        V = ((sketches-a[:,:,None])**2).sum(-1).mean((1,2))
        W = (v**2).sum(-1).mean(1)
        D = ((sketches-Q[:,None,None])*v[:,:,None]).sum(-1).mean((1,2))
        m = np.vstack([Q,P])
        sub = w[:8]
        obs = summarize(m@m.T, np.stack((U,V,W,D),1), sub)
        for j,b in enumerate(sub):
            sq = lambda x:np.sum(x*x)
            centerQ,centerP = b@Q,b@P
            q = Q-centerQ
            g = P-centerP
            dot = lambda x,y:b@np.sum(x*y,1)
            direct = [sq(centerQ-centerP),dot(q-g,q-g),dot(q,g),dot(q,g)/(dot(q,q)*dot(g,g))**.5,
                      (b@D)/((b@(U+V))*(b@W))**.5]
            keys = ['mean_gap2','centered_gap2','contrast','alignment','source']
            np.testing.assert_allclose([obs[k][j] for k in keys],direct,atol=1e-12,rtol=0)
    print('96 direct geometry checks OK')
direct_check()
metrics = [summarize(m,s,w) for m,s in zip(f['grams'],f['stats'])]
r,h,i = metrics
print('metric, R shared independent, shared minus independent, shared minus R')
for k in h:
    print(k,'%.7f %.7f %.7f'%(r[k][0],h[k][0],i[k][0]),ci(h[k]-i[k]),ci(h[k]-r[k]))
for name,v in [('independent',i),('R',r)]:
    align=(h['alignment']-v['alignment'])*(h['scale']+v['scale'])/2
    scale=(h['scale']-v['scale'])*(h['alignment']+v['alignment'])/2
    np.testing.assert_allclose(align+scale,h['contrast']-v['contrast'],atol=1e-12)
    print('shared minus',name,'alignment contribution',ci(align),'scale contribution',ci(scale))

print('relative change in squared mean gap v R (%)',ci(100*(h['mean_gap2']/r['mean_gap2']-1)))
# Exact finite-K multinomial identity for grand mean and within-class scatter.
k = 25
for tag,table in zip(['R','shared','independent'],metrics):
    expected_shift = table['centered_gap2'][0]/k
    print(tag,'bootstrap mean-gap expectation shift and observed',round(expected_shift,7),
          round(table['mean_gap2'][1:].mean()-table['mean_gap2'][0],7))
for key in ['mean_gap2','centered_gap2','raw_gap2','alignment']:
    M=list()
    weights=(1-np.eye(25))/24
    for gram,stat in zip(f['grams'],f['stats']):
        M.append(summarize(gram,stat,weights)[key])
    dif=M[1]-M[0]
    print(key,'shared-R leave-one range',round(dif.min(),7),round(dif.max(),7))
print('relative mean-gap2 pct leave-one range')
x=[summarize(g,s,(1-np.eye(25))/24)['mean_gap2'] for g,s in zip(f['grams'],f['stats'])]
u=100*(x[1]/x[0]-1)
print(round(u.min(),5),round(u.max(),5))

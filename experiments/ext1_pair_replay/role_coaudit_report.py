"""Stress tests for the two head interventions and text condition. Only saved class sums."""
from itertools import combinations
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay'
def read(t):
    return np.load(D/(t+'.npz'))

v = read('role_visualdepth')
r = read('radial')
j,h,t = [read('role_'+k) for k in ('jointhead','headproduct','latentcls')]
u = read('role_metricshift')
y = r['y']
n = np.bincount(y)
np.testing.assert_array_equal(v['n'],n)
np.testing.assert_array_equal(u['n'],n)
assert (v['ev']==u['ev']==j['ev']==h['ev']==t['ev'])
ap = {}
for k,key in enumerate(['G','C','R']):
    ap[key]=v['sums'][k,:,0]
for tag in ['zero','recorded']:
    f = np.load(D.parent/'ext1-visual-error-audit/results'/(tag+'.npz'))
    np.testing.assert_array_equal(y,f['class_id'])
    ap[tag] = np.bincount(y,f['ap_p'][:,0])
for k,name in enumerate(u['tags']):
    ap[name] = u['sums'][k,:,0]
for f,tags in [(j,['shared','independent']),(h,['block','random']),(t,['z','latent','order'])]:
    for k,name in enumerate(tags):
        if name in ap:
            np.testing.assert_allclose(ap[name],f['a'][k,0,:,0],atol=.001,rtol=0)
        ap[name] = f['a'][k,0,:,0]
assert np.isclose(100*ap['B1'].sum()/n.sum(),68.80266,atol=.0001)
print('Full gallery AP. Excluding classes below changes query weights only.')
print(' '.join('%s=%.4f'%(s,100*m.sum()/n.sum()) for s,m in ap.items()))
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
drop=np.array(list(combinations(range(25),5)))
def summary(name,x):
    z = 100*(boot@x)/(boot@n)
    w = 100*(x.sum()-x[drop].sum(1))/(n.sum()-n[drop].sum(1))
    print('%s %+.4f [%+.4f,%+.4f] %d median %+.4f range20 [%+.4f,%+.4f]'%(
        name,100*x.sum()/n.sum(),*np.quantile(z,[.025,.975]),(x>0).sum(),
        np.median(100*x/n),w.min(),w.max()))
for l,refs in [('shared',['recorded','zero','C','R','independent']),
               ('latent',['B1','product','z','order'])]:
    for k in refs:
        summary(l+'-'+k,ap[l]-ap[k])
summary('R-block',ap['R']-ap['block'])
summary('joint_effect-difference',ap['shared']-ap['independent']-ap['R']+ap['block'])
print('class-wise correlation of the two effects',
      np.corrcoef((ap['shared']-ap['independent'])/n,(ap['R']-ap['block'])/n)[0,1])

# Conditional descriptive association for two separately measured interventions.
def correlation(x,y,weights):
    w = weights/weights.sum(1,keepdims=True)
    a = x-(w@x)[:,None]
    b = y-(w@y)[:,None]
    return (w*a*b).sum(1)/np.sqrt((w*a*a).sum(1)*(w*b*b).sum(1))
def residual(x,control):
    Z = np.column_stack([np.ones(25), control])
    return x-Z@np.linalg.lstsq(Z,x,rcond=None)[0]
keep = np.ones((len(drop),25))
keep[np.arange(len(drop))[:,None],drop]=0
W = np.vstack([np.ones(25),boot])
rank = lambda a: a.argsort().argsort()
base = read('role_posnull')
for i,tag in enumerate(['AP','P100','source','AP200']):
    def loadm(j,k):
        return (j['extra'][k,:,0] if i==3 else j['a'][k,0,:,i])/(n if i!=2 else 100)
    x,y = loadm(j,0)-loadm(j,1),loadm(base,0)-loadm(h,0)
    c=correlation(x,y,W)
    b=correlation(x,y,keep)
    print(tag,'Pearson and bootstrap',np.round(np.r_[c[0],np.quantile(c[1:],[.025,.975])],6),
          'Spearman',round(np.corrcoef(rank(x),rank(y))[0,1],6),
          'leave5 correlations',np.round([b.min(),b.max()],6))
    print(tag,'partial (different AP controls)',
          np.round([np.corrcoef(residual(x,ap[k]/n),residual(y,ap[k]/n))[0,1] for k in ('B1','zero','z')],6))

"""Does rank difficulty transfer between disjoint gallery rows?"""
import numpy as np,hashlib,json
from pathlib import Path
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
old=d.parent/'ext1-visual-error-audit/results'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
v=np.load(d/'disjoint.npz');r=np.load(d/'reciprocal.npz');z=np.load(old/'zero.npz')
assert v['code']==sha(here.with_name('disjoint.py')) and all(v[k]==r[k] for k in ['sketch','photo'])
assert sha(old/'zero.npz')==json.loads((old/'zero.json').read_bytes())['sha256']
i,j,s,y=r['pairs'].T;w=1/z['peer_count'][i].astype(float)
obs=v['values'];assert obs.shape==(14179,2,2,6) and np.isfinite(obs).all()
raw,p,n,np_,nn,sr=np.moveaxis(obs,-1,0)
assert np.array_equal(raw.sum((1,2))+sr[:,0].sum(1),v['counts'])
assert np.all(np_[:,:,0].sum(1)+nn[:,0].sum(1)==17099)
for k,counts in zip([i,j],np.split(r['values'][:,61:],2,axis=1)):
    assert np.array_equal(v['counts'][k],counts.sum(1))
print('replayed inversion counts',len(i)*2)
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(name,x,den=1):
    cls=lambda arr:np.bincount(y,weights=w*np.broadcast_to(arr,(len(i),2,2)).mean((1,2)))
    l=cls(x);r=cls(den);sample=(boot@l)/(boot@r)
    print(f'{name:32s}',*(f'{v:.7f}' for v in [l.sum()/r.sum(),*np.quantile(sample,[.025,.975])]),'positive',int((l>0).sum()))
held=(raw[i]-raw[j])[:,::-1,::-1];labels=np.sign(held);acc=[]
for name,signal in [('inversions',raw),('minus positive',-p),('negative',n),('negative minus positive',n-p)]:
    sign=np.sign(signal[i]-signal[j]);correct=.5+.5*sign*labels;acc.append(correct)
    show(name+' accuracy',correct)
    show(name+' gap',sign*held,abs(held))
show('positive minus negative acc',acc[1]-acc[2]);show('margin minus positive acc',acc[3]-acc[1])
assert sha(d/'disjoint.npz')=='d4cad99b3d699d3205917bb7d5874e398a843e0b0aef9b0a2166095ac9f1a618'
extra=np.load(d/'tail.npz')
assert extra['code']==sha(here.with_name('tail.py')) and extra['inputs']==sha(d/'disjoint.npz')
tail,ap_loss=np.moveaxis(extra['values'],-1,0)
assert np.isfinite(tail).all() and np.all((ap_loss>=0)&(ap_loss<=1))
assert (tail>=n-1e-7).all()
for target,h in [('raw',raw),('ap',ap_loss)]:
    held=(h[i]-h[j])[:,::-1,::-1];labels=np.sign(held);acc=[]
    for name,signal in [('positive',-p),('tail',tail),('neg',n),('self',h)]:
        sign=np.sign(signal[i]-signal[j]);correct=.5+.5*sign*labels;acc.append(correct)
        show(target+' '+name+' accuracy',correct)
        show(target+' '+name+' gap',sign*held,abs(held))
    show(target+' pos minus tail',acc[0]-acc[1]);show(target+' tail minus mean',acc[1]-acc[2])
assert sha(d/'tail.npz')=='c53ca0e8d6e988de184c1736a4b8d76a68fb2a861ff35b4ca35840c80f83d9e8'
# Compare only shift-invariant statistics for a given sketch and split.
for name,outcome in [('raw',raw),('ap',ap_loss)]:
    held=(outcome[i]-outcome[j])[:,::-1,::-1]; yy=np.sign(held);acc=[]
    for label,measure in [('class separation',n-p),('tail height',tail-n),('tail minus positive',tail-p)]:
        ss=np.sign(measure[i]-measure[j]);c=.5+.5*ss*yy;acc.append(c)
        show(name+' '+label+' acc',c);show(name+' '+label+' gap',ss*held,abs(held))
    show(name+' class minus height',acc[0]-acc[1]);show(name+' class minus tail gap',acc[0]-acc[2])

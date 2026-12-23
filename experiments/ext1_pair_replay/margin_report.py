"""Check hashes, AP identity and cosine overlap, then bootstrap gallery comparisons."""
import hashlib,numpy as np
from pathlib import Path
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
s=lambda f:hashlib.sha256(here.with_name(f).read_bytes()).hexdigest()
p=np.load(d/'margin.npz');ref=np.load(d/'rank-diagnostic.npz')
assert str(p['code'])==s('margin.py') and str(p['helper'])==s('rank_diagnostic.py')
assert max(p['err'])<1e-6 and all(p[k]==ref[k] for k in ['q','g'])
t=p['table'];assert t.shape==(2,25,3,10) and np.isfinite(t).all()
np.testing.assert_allclose(t[0,:,0,0],ref['table'][:,:,0].sum(1),atol=1e-7,rtol=0)
np.testing.assert_allclose(t[1,:,0,0],np.bincount(np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')['class_id']),atol=1e-6)
b=np.random.default_rng(42).multinomial(25,np.full(25,1/25),5000)
def show(k,x,w):
    lo,hi=np.quantile((b@x)/(b@w),[.025,.975]);print(f'{k:16s} {x.sum()/w.sum():.7f} [{lo:.7f},{hi:.7f}]')
for i,key in enumerate(['AP','uniform']):
    for j,subset in enumerate(['bracket','near'],1):
        print(key,subset)
        w,dh,dl,h,l,v,gt,hgt,lgt,cp=t[i,:,j].T
        assert min(w)>0 and np.all(w<=t[i,:,j-1,0]+1e-6)
        show('coverage',w,t[i,:,0,0]);show('gap high',dh,w);show('gap low',dl,w)
        show('C high minus p',h,w);show('C low minus p',l,w);show('C matched - p',v,w)
        show('matched > p',gt,w);show('C positive',cp,w);print('positive classes',sum(v>0))

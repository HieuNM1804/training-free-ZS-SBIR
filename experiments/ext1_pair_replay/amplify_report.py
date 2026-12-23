from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'amplify.npz';R=np.load(f)
assert sha(f)=='4b837ebd6171ad233a38910a98a1085b48bf27b95d6fc8ce40654ea1f5467bab'
assert R['code']==sha(here.with_name('amplify.py')) and R['ref']==sha(d/'paired_choice.npz')
assert R['weights']==sha(here.parents[1]/'ext1_visual_error_audit/weight_diagnostic.py')
assert R['cache']==np.load(d/'paired_choice.npz')['cache']
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
v=R['x']@W.T;assert (v[0]>0).all();g=v/v[0]
def show(k,v):print(k,*[round(float(x),6) for x in [v[0],*np.quantile(v[1:],[.025,.975])]])
for i,name in [(0,'raw'),(2,'unit')]:
    print(name);diff=g[:,i+1]-g[:,i]
    for j,tag in enumerate(['M','proj','B'],1):
        show(tag+' common',g[j,i]);show(tag+' differential',g[j,i+1]);show(tag+' gap',diff[j])
    show('gap M-proj',diff[1]-diff[2])

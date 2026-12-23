from pathlib import Path
import hashlib, json, numpy as np
d=Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay'; e=d.parent/'fixed-prefix-routing/results';v=d.parent/'ext1-visual-error-audit/results'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(key,expected):
    p=e/(key+'-sketchy_1.json');assert sha(p)==expected;m=json.loads(p.read_bytes());f=p.with_suffix('.npz');assert sha(f)==m['npz_sha256'];return np.load(f),m
b,h=get('explicit','5e596631e10c7747b3cca8b545097a4fcb109c81b5820b6cdd03c551e600cd4b')
a,k=get('compare','5d96c41a5912772190681d1bbc558f821650da29087809f2cf1c9dd8d10d0142')
z=np.load(v/'zero.npz');meta=json.loads((v/'zero.json').read_bytes());assert h['text']==k['text'] and h['coverage']==k['coverage']
for role in ['photo','sketch']:assert h['coverage'][role]['path_sha256']==meta['coverage'][role]
for key in ['query_index','class_id','source_id']:
    for arr in [a,b]:np.testing.assert_array_equal(arr[key],z[key])
np.testing.assert_allclose(b['explicit_b1'],a['b1'][:,:2],atol=3e-5,rtol=0)
assert sha(d/'gram_common.npz')=='4c2f0ceb45e429010e4a258bbffc988a4b9180299b0732cfc1e39012e446395d'
F,G,A=1-np.load(d/'gram_common.npz')['x'].sum(2);B=b['explicit_b1'][:,0].astype(float);W,P=[a[key][:,0].astype(float) for key in ['raw','product']]
y=z['class_id'];s=z['source_id'];n=np.bincount(y);w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def out(label,u,c=y,wt=None):
    if wt is None:wt=np.ones(len(u))
    num=np.bincount(c,weights=100*u*wt);den=np.bincount(c,weights=wt);ci=np.quantile((w@num)/(w@den),[.025,.975]);print(label,'%.5f [%.5f, %.5f] %d/25'%(num.sum()/den.sum(),*ci,(num>0).sum()))
vals=dict(B=B,W=W,P=P,F=F,g=G,A=A)
for key,t in vals.items():out(key,t)
for key,x in [('W-B',W-B),('P-W',P-W),('P-B',P-B),('A-B',A-B),('A-W',A-W),('A-P',A-P)]:out(key,x)
pairs=np.load(d/'reciprocal.npz')['pairs'];i,j,_,_=pairs.T
assert np.all(s[i]==s[j]) and len(i)==35852
blank=np.load(d/'ink_vote.npz')['x'][:,1,0];ratio=np.load(d/'euclid.npz')['ratio']
margin=np.load(d/'ink_write.npz')['x'][:,:,0,3].astype(float).sum(1)
for mask in (i!=j,blank[i]==blank[j]):
    l,r=i[mask],j[mask];c=y[l];_,inv=np.unique(s[l],return_inverse=True);wt=1/np.bincount(inv)[inv]
    print('pairs',len(l),len(np.unique(inv)))
    def delta(t):return t[l]-t[r]
    def sign(t):return np.sign(delta(t))
    for label,order in [('higher F ratio',ratio[:,1]),('higher N ratio',ratio[:,0]),('higher MLP unit margin',margin)]:
        print(label)
        for name,t in list(vals.items())+[('P-W',P-W),('W-A',W-A),('A-F',A-F)]:out(name,sign(order)*delta(t),c,wt)
    for key,t in [('W',W),('P',P),('B',B)]:
        non=(sign(t)!=0)&(sign(A)!=0);out('same better A vs '+key,(sign(t)==sign(A)).astype(float),c,wt*non)
    for tag,t in [('W',W),('P',P),('A',A),('B',B)]:out('within abs gap '+tag,abs(delta(t)),c,wt)
    # Weight the pair by the absolute AP gap of the first method, without thresholding.
    for name,x,t in [('A vs W',A,W),('W vs A',W,A),('A vs P',A,P),('W vs B',W,B),('B vs W',B,W)]:
        weight=wt*abs(delta(x));part=.5*(1+sign(t)*sign(x));out('continuous '+name,part,c,weight)
        out('signed difference '+name,delta(x)*sign(t),c,wt)
        large=abs(delta(x))>=.10
        print('large count '+name,int(large.sum()),'sources',len(np.unique(s[l[large]])))
        out('large '+name,part,c,wt*large)
        out('large pair count '+name,part,c,large.astype(float))
        out('large signed '+name,delta(x)*sign(t),c,wt*large)

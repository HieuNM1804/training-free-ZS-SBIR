"""P216 exact bounds on three binary decisions, after evaluation only."""
from pathlib import Path
import numpy as np, json, hashlib, itertools
from collections import defaultdict
D=Path('ket-qua/anh-anh');P=D/'P216';S=D/'P208'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def solve(ab,cb,ac,wrong=None,right=None):
    x,y=ab;u,v=cb;g,h=ac
    I=x+v-g
    assert np.array_equal(I,u+y-h)
    # A and C reversing B jointly: I shares t fixes and I-t harms.
    lo=np.maximum(0,I-np.minimum(y,v));hi=np.minimum(I,np.minimum(x,u))
    if wrong is not None:lo=np.maximum(lo,x+u-wrong)
    if right is not None:hi=np.minimum(hi,I-y-v+right)
    assert (lo<=hi).all()
    return np.array([I,x+y+u+v-I,lo,hi,I-hi,I-lo,x+y-I,u+v-I,x,u,y,v])

def test():
    # All histograms of 8 binary outcomes with at most 6 trials.
    z=list(itertools.product(range(2),repeat=3));g=defaultdict(list)
    for l in range(1,7):
        for ix in itertools.combinations_with_replacement(range(8),l):
            b,a,c=np.array([z[i] for i in ix]).T
            d=lambda x,y:((x>y).sum(),(x<y).sum())
            key=(d(a,b),d(c,b),d(a,c),sum(1-b),sum(b))
            g[key].append((sum((b==0)&(a==1)&(c==1)),sum((b==1)&(a==0)&(c==0))))
    for key,X in g.items():
        a=solve(*key);V=np.array(X)
        assert np.array_equal(a[2:6],np.stack([V.min(0),V.max(0)],1).ravel())
        assert (V.sum(1)==a[0]).all()
    print('validated',len(g),'observations',sum(map(len,g.values())))

FIELDS='intersection union shared_fix_min shared_fix_max shared_harm_min shared_harm_max a_only c_only fix_a fix_c harm_a harm_c'.split()

def load():
    v=read(S/'validation.json');assert v['baseline_exact'] and v['N']==14179
    seen=set();parts=[];meta=None
    for s in v['shards']:
        files=sorted((S/'segments'/str(s['shard'])).glob('*.npz'))
        assert len(files)==len(s['segments'])==71 and s['exit']==0
        for f,h in zip(files,s['segments']):
            m=read(f.with_suffix('.json'));assert sha(f)==m['sha']==h
            if not meta:meta=m
            assert all(m[k]==meta[k] for k in ('pairs','modes','classes','pair_fields'))
            with np.load(f) as z:
                seen.update(z['sketches']);parts.append([z[k].astype(np.int64) for k in ['class_ids','pair_changes','hits200']])
    y,counts,hits=map(np.concatenate,zip(*parts));assert len(y)==len(seen)==14179
    assert m['pair_fields'][:6]==['fixed','broken','fixed_pos_old_gt200','broken_pos_old_gt200','entered200','left200']
    def pair(a,b,col):
        i,j=map(m['modes'].index,[a,b]);both=[i,j] in m['pairs']
        k=m['pairs'].index([i,j] if both else [j,i]);d=counts[:,k,col:col+2].T
        if not both:d=d[::-1]
        if col==4:assert np.array_equal(hits[:,i]-hits[:,j],d[0]-d[1])
        return d
    return y,pair,hits[:,m['modes'].index('Best202')]

if __name__=='__main__':
    test();y,pair,H=load();B='Best202';A='OnlyP';W=np.random.default_rng(42).multinomial(25,np.full(25,.04),size=10000)
    out=dict(validation=sha(S/'validation.json'),plan=sha(P/'plan.md'),code=sha(Path(__file__)),seed=42,n=10000)
    for c,threshold in [('ProfileP',.5),('RanksP',.9)]:
        s=out[c]={};ratios=[]
        for tag,col in [('pairs',0),('membership',4)]:
            r=solve(pair(A,B,col),pair(c,B,col),pair(A,c,col),right=H if col else None)
            t=np.stack([np.bincount(y,weights=x,minlength=25) for x in r]);assert (t[1]>0).all()
            d=np.column_stack([t[:2].sum(1),t[:2],t[:2]@W.T]);ratios.append(d[0]/d[1]);s[tag]=dict(zip(FIELDS,r.sum(1).tolist()))
        for name,x,h in [('pair_J',ratios[0],threshold),('top200_J',ratios[1],None),('gap',ratios[0]-ratios[1],0 if c=='ProfileP' else None)]:
            lo,hi=np.quantile(x[26:],[.025,.975]);u=int((x[1:26]>(h or 0)).sum());s[name]=dict(estimate=float(x[0]),ci95=[lo,hi],above=u,threshold=h,passed=bool(lo>h and u>=17) if h is not None else None)
    print(json.dumps(out,indent=1));dest=P/'decision.json';data=(json.dumps(out,indent=2,allow_nan=False)+'\n').encode()
    if dest.exists():assert dest.read_bytes()==data
    else:dest.write_bytes(data)

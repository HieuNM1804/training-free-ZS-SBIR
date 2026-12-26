"""Run from the study root. Uses only post-evaluation per-query metrics."""
import json, hashlib
from pathlib import Path
import numpy as np
D=Path('ket-qua/anh-anh')
read=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()

def load(t):
    d=D/t
    v=read(d/'validation.json')
    assert v['baseline_exact'] and v['N']==14179 and sha(d/'visual.tgz')==v['bundle']
    ids=[]
    labels=[]
    blocks=[]
    names=None
    for g in v['shards']:
        paths=sorted((d/'segments'/str(g['shard'])).glob('*.npz'))
        assert len(paths)==len(g['segments'])==71 and g['exit']==0
        for f,h in zip(paths,g['segments']):
            m=read(f.with_suffix('.json'))
            assert sha(f)==m['sha']==h and m['gallery_sha']==v['gallery']
            if names is None: names=m['modes']
            assert names==m['modes']
            with np.load(f,allow_pickle=False) as z:
                ids.extend(z['sketches'])
                labels.extend(z['class_ids'])
                blocks.append(np.stack([z['ap_all'],z['ap200']],axis=-1))
    assert len(set(ids))==len(ids)==14179 and len(set(names))==len(names)
    ix=np.argsort(ids)
    data=np.concatenate(blocks)[ix].astype(float)*100
    assert np.isfinite(data).all() and data.min()>=0 and data.max()<=100
    return v['gallery'],np.array(ids)[ix],np.array(labels)[ix],dict(zip(names,data.transpose(1,0,2)))

g,i,y,a=load('P207')
h,j,z,b=load('P210')
assert g==h and np.array_equal(i,j) and np.array_equal(y,z)
common=set(a)&set(b)
assert len(common)==9 and all(np.array_equal(a[k],b[k]) for k in common)
_,y,n=np.unique(y,return_inverse=True,return_counts=True)
assert len(n)==25
W=np.random.default_rng(42).multinomial(25,[.04]*25,size=10000)
count=lambda mask: np.bincount(y,weights=mask,minlength=25)

def summary(s):
    bs=W@s/(W@n)
    loo=(s.sum()-s)/(n.sum()-n)
    return dict(mean=s.sum()/n.sum(),ci=np.quantile(bs,[.025,.975]).tolist(),
                up=int((s>0).sum()),loo=[loo.min(),loo.max()],by_class=(s/n).tolist())

def envelope(x):
    lo=x.min(axis=0); hi=x.max(axis=0)
    return dict(summary(count(lo)),positive=int((lo>0).sum()),negative=int((hi<0).sum()),
                mixed=int(((lo<0)&(hi>0)).sum()),ties=int(((lo==0)|(hi==0)).sum()))

def overlap(x,Z):
    X=x>0
    obs=count(X&Z)
    expected=count(X)*count(Z)/n
    return dict(summary((obs-expected)*100),both=int(obs.sum()),first=int(X.sum()),second=int(Z.sum()),
                expected_pct=float(expected.sum()/n.sum()*100))

result=dict(N=len(i),counts=n.tolist(),source={t:sha(D/t/'validation.json') for t in ('P207','P210')},seed=42,B=10000)
f=read(D/'P210/factorial.json')
for col,metric in enumerate(['ap','ap200']):
    q1=[];q0=[];p0=[]
    for prefix in ('DP','DD','PP','PD'):
        u,v,r,t=[b['RFP' if prefix+v=='DP00' else prefix+v][:,col] for v in ('00','10','01','11')]
        for name,collection,diff in [('q1',q1,r-t),('q0',q0,u-v),('p0',p0,r-u)]:
            assert abs(diff.mean()-f[metric][prefix+'_'+name]['mean'])<1e-5,(metric,prefix,name,diff.mean(),f[metric][prefix+'_'+name])
            collection.append(diff)
    z=(np.array(q1)>0).all(axis=0)
    res={label:envelope(np.array(x)) for label,x in [('q1',q1),('q0',q0),('p0',p0),('eight',q1+q0)]}
    for label,l,r in [('native','NativeQOff','CLIP'),('text','TextQOff','TextNative'),('route','Best202','SketchOn')]:
        res[label]=overlap((a[l]-a[r])[:,col],z)
    result[metric]=res
    for name,x in res.items():
        print(metric,name,{k:v for k,v in x.items() if k not in ('by_class','loo')})
result['verdict']={k:bool(result['ap'][key]['ci'][0]>0 and result['ap'][key]['up']>=17) for k,key in [('H1','q1'),('H2','native')]}
print(result['verdict'])
(D/'P226'/'decision.json').write_bytes((json.dumps(result,indent=2,allow_nan=False)+'\n').encode())

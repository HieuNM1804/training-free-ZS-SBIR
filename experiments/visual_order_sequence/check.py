"""Paired comparisons of fixed readouts, using scored Ext-1 records only."""
import numpy as np,hashlib,json
from pathlib import Path
D=Path('ket-qua/anh-anh')
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def load(t):
    d=D/t; v=read(d/'validation.json'); assert v['baseline_exact'] and v['N']==14179 and sha(d/'visual.tgz')==v['bundle']
    names=None; Q=[]; Y=[]; X=[]
    for g in v['shards']:
        fs=sorted((d/'segments'/str(g['shard'])).glob('*.npz'))
        assert len(fs)==len(g['segments'])==71 and g['exit']==0
        for f,h in zip(fs,g['segments']):
            m=read(f.with_suffix('.json'));assert sha(f)==h==m['sha'] and m['gallery_sha']==v['gallery']
            if names is None:names=m['modes']
            assert names==m['modes']
            with np.load(f,allow_pickle=False)as z:
                Q.extend(z['sketches']);Y.extend(z['class_ids'])
                a,z200,late=[z[key].astype(float)*100 for key in ('ap_all','ap200','ap1001_end')]
                early=sum(z[key].astype(float)*100 for key in ('ap1_100','ap101_200','ap201_1000'))
                assert abs(a-early-late).max()<4e-5
                X.append(np.stack((a,z200,late,2*late-a,-z['path_data'][:,7,:,1],z['hits200']),axis=-1))
    assert len(Q)==len(set(Q))==14179 and len(set(Y))==25
    ix=np.argsort(Q);x=np.concatenate(X)[ix];assert np.isfinite(x).all()
    return v['gallery'],np.array(Q)[ix],np.array(Y)[ix],dict(zip(names,x.transpose(1,0,2)))

g,ids,y,D4=load('P204');g5,j,y5,D5=load('P205')
assert g==g5 and np.array_equal(ids,j) and np.array_equal(y,y5)
common=sorted(set(D4)&set(D5));assert len(common)>=8
for name in common:np.testing.assert_array_equal(D4[name],D5[name])
N=np.bincount(y);assert len(N)==25
W=np.random.default_rng(42).multinomial(25,[.04]*25,size=10000)

def stat(x):
    s=np.bincount(y,weights=x);ybar=s/N
    lo,hi=np.quantile((W@s)/(W@N),[.025,.975]);up=int((s>0).sum())
    return dict(mean=x.mean(),ci=[lo,hi],up=up,classes=ybar.tolist(),passed=bool(lo>0 and up>=17))

metrics=['ap','ap200','deep','deep_minus_rest','within_gain','hits']
out=dict(N=len(y),common=common,sources={t:sha(D/t/'validation.json') for t in ['P204','P205']})
for name in 'RU':
    L,O,S,F=[D4[name+k] for k in ('L','Order','Shape','FP')]
    a,b=O-L,F-S
    u,v=S-L,F-O
    np.testing.assert_allclose(a+v,u+b,atol=1e-12)
    low=np.minimum(a,b);high=np.maximum(a,b)
    delta=low-np.maximum(u,v)
    vals=dict(first=a,last=b,order_first=u,order_last=v,lower=low,upper=high,dominance=delta,interaction=b-a)
    if name=='R':R=low
    else:vals['vs_U']=R-high
    res=out[name]={}
    for col,tag in enumerate(metrics):
        res[tag]={k:stat(x[:,col]) for k,x in vals.items()}
        res[tag]['signs']=[int(((a[:,col]>0)&(b[:,col]>0)).sum()),int(((a[:,col]<0)&(b[:,col]<0)).sum()),int((a[:,col]*b[:,col]<0).sum())]
checks=[out['R']['ap']['lower'],out['R']['ap']['dominance'],out['R']['deep_minus_rest']['lower'],out['U']['ap']['vs_U']]
out['verdict']=dict(H1=checks[0]['passed'] and checks[1]['passed'],H2=checks[2]['passed'],H3=checks[3]['passed'])
for key in 'RU':
    for tag in metrics:
        print(key,tag,{k:(round(val['mean'],4),np.round(val['ci'],4).tolist(),val['up']) for k,val in out[key][tag].items() if k in ('first','last','lower','dominance','vs_U')},out[key][tag]['signs'])
print(out['verdict'])
(D/'P230/decision.json').write_bytes((json.dumps(out,allow_nan=False,indent=2)+'\n').encode())

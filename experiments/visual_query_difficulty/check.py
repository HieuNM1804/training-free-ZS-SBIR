"""P214. Evaluator only. No features or predictions are produced."""
from pathlib import Path
import numpy as np, re, json, hashlib
D=Path('ket-qua/anh-anh');P=D/'P208';out=D/'P214'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
rd=lambda f:json.loads(f.read_bytes())
def load():
    v=rd(P/'validation.json');assert v['baseline_exact'] and v['N']==14179
    rows=[];refs=None
    for s in v['shards']:
        files=sorted((P/'segments'/str(s['shard'])).glob('*.npz'))
        assert len(files)==len(s['segments'])==71 and s['exit']==0
        for f,h in zip(files,s['segments']):
            m=rd(f.with_suffix('.json'));assert h==sha(f)==m['sha']
            if refs is None:refs=m['modes']
            assert refs==m['modes']
            with np.load(f,allow_pickle=False)as a:
                rows.append([a[k]for k in ('sketches','class_ids','ap_all','ap1001_end','path_data')])
    keys,y,ap,late,z=map(np.concatenate,zip(*rows))
    assert len(keys)==len(set(keys))==14179
    src,ix=np.unique([re.sub(r'-[0-9]+\.png$','',x) for x in keys],return_inverse=True);ix=ix.ravel()
    assert len(src)==2500
    ap=ap.astype(float)*100;late=late.astype(float)*100
    i=refs.index('ProfileP');j=refs.index('Best202')
    delta=ap[:,i]-ap[:,j]
    assert (delta>0).sum()==5126 and abs(delta.mean()-1.002257095)<1e-7
    return y,ix,ap[:,refs.index('CLIP')],ap[:,refs.index('FP')],np.stack((delta,late[:,i]-late[:,j],z[:,7,i,1]-z[:,7,j,1],np.maximum(delta,0),np.minimum(delta,0),delta>0),1)
W=np.random.default_rng(42).multinomial(25,[.04]*25,10000)
fields=['ap','late','within','positive','negative','fraction_up']

def analyze(y,g,base,X):
    groups=np.split(np.argsort(g),np.cumsum(np.bincount(g))[:-1]);buckets=[[] for _ in range(25)]
    counts=[0,0,0];nempty=0
    for a in groups:
        k=int(y[a[0]]);assert (y[a]==k).all();t=np.median(base[a]);lo=a[base[a]<t];hi=a[base[a]>t]
        counts[2]+=len(a)-len(lo)-len(hi)
        if not len(lo) or not len(hi):nempty+=1;continue
        counts[0]+=len(lo);counts[1]+=len(hi)
        buckets[k].append([X[lo].mean(0),X[hi].mean(0)])
    assert all(map(len,buckets))
    means=np.stack([np.mean(b,axis=0)for b in buckets]);diff=means[:,0]-means[:,1]
    ci=np.quantile(W@diff/25,[.025,.975],axis=0)
    a=dict(hard=means[:,0].mean(0).tolist(),easy=means[:,1].mean(0).tolist(),delta=diff.mean(0).tolist(),lo=ci[0].tolist(),hi=ci[1].tolist(),up=(diff>0).sum(0).tolist(),class_pairs=means.tolist(),n=counts,unpaired=nempty,counts=list(map(len,buckets)))
    a['passed']=a['lo'][0]>0 and a['up'][0]>=17
    print('hard easy median',counts,nempty,'pass',a['passed'])
    for i,k in enumerate(fields):print(k, *[round(a[t][i],4)for t in ('hard','easy','delta','lo','hi','up')])
    return a
if __name__=='__main__':
    y,ix,clip,fp,X=load();s={}
    for v,q in [('CLIP',clip),('FP',fp)]:
        for n,g in [('class',y),('source',ix)]:
            print(v,n);s[v+'_'+n]=analyze(y,g,q,X)
    print('global',X.mean(0));data=dict(results=s,columns=fields,all_queries=X.mean(0).tolist(),code=sha(Path(__file__)),lock=sha(out/'plan.md'),inputs=sha(P/'validation.json'))
    b=(json.dumps(data,indent=2,allow_nan=False)+'\n').encode();f=out/'decision.json'
    if f.exists():assert f.read_bytes()==b
    else:f.write_bytes(b)

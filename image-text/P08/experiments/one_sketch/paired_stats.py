from pathlib import Path
import sys, hashlib, json
import numpy as np

def summarize(path):
    s=json.loads((path/'summary.json').read_text())
    a=json.loads((path/'audit.json').read_text())
    for n in ['audit','paired']:
        assert hashlib.sha256((path/('audit.json' if n=='audit' else 'paired.npz')).read_bytes()).hexdigest()==s[n+'_sha256']
    assert a['rejected_two'] and all(v['passed'] for v in a['modes'].values())
    print('worker',s['worker'],'seconds',s['mean_worker_roundtrip_s'])
    with np.load(path/'paired.npz') as r:
        y=r['class_ids']; m=r['ap_all'].astype(float); ref=list(r['modes']).index('Z')
        counts=np.bincount(y)
        x=(m-m[:,ref:ref+1])*100
        sums=np.stack([x[y==i].sum(0) for i in range(len(counts))])
        draws=np.random.default_rng(42).integers(len(counts),size=(10000,len(counts)))
        ci=np.quantile(sums[draws].sum(1)/counts[draws].sum(1)[:,None],[.025,.975],axis=0)
        rows=[]
        for i,name in enumerate(r['modes']):
            row=[str(name),100*m[:,i].mean(),x[:,i].mean(),*ci[:,i],float((r['hits200'][:,i]-r['hits200'][:,ref]).mean())]
            rows.append(row);print(row)
        (path/'bootstrap.json').write_text(json.dumps(dict(seed=42,class_draws=10000,fields=['mode','map','delta','lo95','hi95','delta_hits200'],rows=rows),indent=2),encoding='utf8')

if __name__=='__main__': summarize(Path(sys.argv[1]))

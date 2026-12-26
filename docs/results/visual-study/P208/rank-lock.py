import numpy as np,json,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
read=lambda f:json.loads(f.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(D/'rank-lock.md')=='fb16b986144502a7e0853c3f0ab8f22bcdaaec26cd22e991524b8bc3465d3177'
def summarize(y,ap,hits,changes,m):
    keep=y>=8;y=y[keep]-8;ap=ap[keep]*100;changes=changes[keep];hits=hits[keep].astype(float)
    assert len(y)==9459 and len(np.unique(y))==17
    n=np.bincount(y);W=np.random.default_rng(42).multinomial(17,np.full(17,1/17),size=10000)
    def ci(x):
        z=np.bincount(y,weights=x)
        return dict(mean=float(x.mean()),up=int((z>0).sum()),ci95=np.quantile((W@z)/(W@n),[.025,.975]).tolist())
    def compare(i,j):
        assert [i,j] in m['pairs']
        c=changes[:,m['pairs'].index([i,j])].sum(0)
        assert c[4]-c[5]==(hits[:,i]-hits[:,j]).sum()
        return dict(ap=ci(ap[:,i]-ap[:,j]),hits=ci(hits[:,i]-hits[:,j]),flow=dict(zip(m['pair_fields'],map(int,c))))
    z={m['modes'][i]+'-'+m['modes'][j]:compare(i,j)for i,j in [(12,8),(12,15),(9,12),(9,8),(18,12),(19,12),(9,19),(9,18)]}
    a,b=[z['Ranks-'+q]['ap']for q in ['Best202','Profile']];lo,hi=z['Joint-Ranks']['ap']['ci95']
    return dict(n=len(y),A=all(t['ci95'][0]>0 and t['up']>=12 for t in [a,b]),B=hi<.5,equiv=lo>-.5 and hi<.5,interaction=ci(ap[:,9]+ap[:,12]-ap[:,18]-ap[:,19]),tests=z)

def main(test=False):
    rows=[];tags=None
    for f in sorted((D/'segments').glob('*/*.npz')):
        if not f.with_suffix('.json').exists():continue
        meta=read(f.with_suffix('.json'));assert sha(f)==meta['sha']
        fields=[meta[k]for k in ('modes','pairs','pair_fields')]
        if tags is None:tags=fields
        assert tags==fields
        with np.load(f,allow_pickle=False)as a:
            rows.append(tuple(a[k] for k in ('class_ids','ap_all','hits200','pair_changes','sketches')))
    y,ap,h,flow,s=map(np.concatenate,zip(*rows))
    assert len(set(s))==len(y)
    if test:
        rng=np.random.default_rng(42);ix=rng.integers(0,min(2800,len(y)),9459);labels=np.arange(9459)%17+8
        u=summarize(labels,ap[ix],h[ix],flow[ix],meta)
        a=u['tests']['Joint-Ranks']['ap']['mean']
        assert abs(a-(ap[ix,9].astype(float)-ap[ix,12]).mean()*100)<1e-6
        print('synthetic cluster test passed');return
    assert len(y)==14179 and len(rows)==142
    valid=read(D/'validation.json');assert valid['baseline_exact'] and max(read(D/'decision.json')['maximum_absolute_error_P203'].values())==0
    result=summarize(y,ap.astype(float),h,flow,meta);result['lock']=sha(D/'rank-lock.md');result['validation']=sha(D/'validation.json');result['script']=sha(Path(__file__))
    b=(json.dumps(result,indent=2,allow_nan=False)+'\n').encode();f=D/'rank-lock.json'
    if f.exists():assert f.read_bytes()==b
    else:f.write_bytes(b)
    print(result)
if __name__=='__main__':
    import sys
    main('--test' in sys.argv)

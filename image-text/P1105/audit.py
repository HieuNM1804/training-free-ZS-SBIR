from pathlib import Path
import numpy as np, hashlib, json, zipfile, io, csv
D=Path(__file__).resolve().parent
rows=[]
for s,n in [(1,300),(2,252)]:
    with zipfile.ZipFile(D.parent/f'P1104/ph1104a-{s}.zip') as z:
        key=f'split{s}/{n:05}'
        data=z.read(key+'.npz');assert hashlib.sha256(data).hexdigest()==json.loads(z.read(key+'.json'))['sha']
        a=dict(np.load(io.BytesIO(data),allow_pickle=False))
    assert list(a['modes'][[25,28]])==['P376','Cross']
    y=a['label'];c=len(np.unique(y));assert (np.bincount(y)==12).all()
    m=a['metrics'].astype(float)*100; a0=m[:,25,2*s-2];b=m[:,28,2*s-2];d=b-a0
    assert np.array_equal(m[:,25],m[:,30])
    W=np.random.default_rng(42).multinomial(c,[1/c]*c,10000)
    def emit(tag,v):
        avg=np.bincount(y,weights=v)/12;ci=np.quantile(W@avg/c,[.025,.975]);rows.append([s,tag,len(y),v.mean(),*ci]);print(s,tag,np.round(rows[-1][3:],4))
    for key,v in [('baseline',a0),('cross',b),('net',d),('gross_gain',d.clip(0)),('gross_loss',(-d).clip(0)),('oracle',np.maximum(a0,b)),('up5',100.*(d>=5)),('down5',100.*(d<=-5))]:emit(key,v)
    other=np.diff(a['source'][:,[1,4],1],axis=1).ravel()*100
    emit('all_other',other);emit('all_source',m[:,28,0]-m[:,25,0]-other)
    old,new=([set(t[h])for t,h in zip(a['top'][:,j],a['hits'][:,j].astype(bool))]for j in (1,4))
    for name,sign in [('entered',1),('left',-1)]:emit(name,np.array([len(b-a if sign==1 else a-b)for a,b in zip(old,new)]))
with (D/'summary.csv').open('w',newline='')as f:
    o=csv.writer(f);o.writerow('split metric n mean lo hi'.split());o.writerows(rows)

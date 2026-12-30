import csv,hashlib,json,io,sys,zipfile
from pathlib import Path as P
import numpy as np
rows=[]; checks=[]
for i,n in [(1,1000),(2,840)]:
    z=zipfile.ZipFile(f'{sys.argv[1]}-{i}.zip');get=lambda f:z.read(f'split{i}/'+f);meta=lambda f:json.loads(get(f+'.json'))
    raw=get(f'{n:05}.npz');assert hashlib.sha256(raw).hexdigest()==meta(f'{n:05}')['sha'];a=np.load(io.BytesIO(raw));y=a['y'];idx=a['idx'];c=n//40
    assert len(set(a['src']))==n and (np.bincount(y)==40).all() and (np.bincount(y[:12*c])==12).all()
    assert meta('proof/result')['passed'] and meta('done')['n']==n
    old=np.load(f'../P1052/p1052{i-1}.npz');assert meta('index')['rgb']==str(old['sha']) and np.array_equal(old['y'][idx],y)
    err=np.abs(a['ap'][:,3,2*i-2]-old['ap'][idx,0,23])*100
    print(i,'AP',a['ap'][:,:,2*i-2].mean(0)*100,'mean max error',err.mean(),err.max());checks.append([i,n,err.mean(),err.max(),meta('proof/result')['exact_rank_metrics']])
    w=np.random.default_rng(42).multinomial(c,np.full(c,1/c),10000)
    for group,mask in [('all',y>=0),('hard',a['discovery']<.5),('easy',a['discovery']>=.5),('new',np.arange(n)>=c*12)]:
        tot=w@np.bincount(y[mask],minlength=c)
        for label in ('hard','uniform','other'):
            ss,sp,same=a[label][mask].transpose(1,2,0);gap=ss-sp
            for method,v in [('ss',ss),('sp',sp),('same',same),('gap',gap),('change',np.array([gap[3]-gap[2]]))]:
                for j,x in enumerate(v):
                    t=np.bincount(y[mask],weights=x,minlength=c);lo,hi=np.quantile((w@t)[tot>0]/tot[tot>0],[.025,.975]);r=[i,group,mask.sum(),label,method,['CLIP','FP','AR','P376'][j] if method!='change' else 'P376-AR',x.mean(),lo,hi];rows.append(r)
                    if group in ('all','hard') and label=='hard' and j in (2,3):print(*r[:6],*np.round(r[6:],2))
for path,header,table in [('summary','split group count rival contrast model mean lo hi',rows),('checks','split n avg_diff max_diff exact_rank_metrics',checks)]:
    with open(path+'.csv','w',newline='') as f:
        writer=csv.writer(f);writer.writerow(header.split());writer.writerows(table)

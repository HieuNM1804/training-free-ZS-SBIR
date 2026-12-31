from pathlib import Path as P
import csv,hashlib,json,sys,numpy as np
r=P(__file__).resolve().parent

def read(path,sha):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
    return np.load(path,allow_pickle=False)

def audit(tag):
    rows=[]; base=read(r.parent/'records/replica80_ap.npz',json.loads((r.parent/'replica80.audit.json').read_text(encoding='utf-8-sig'))['sha256'])
    for j in '12':
        z=read(r/f'{tag}_{j}_ap.npz',json.loads((r/f'{tag}.audit.json').read_text())[j]);y=z['y'];n=len(y);assert np.array_equal(base[j+'y'],y)
        all0=dict(zip(base[j+'names'],base[j+'ap'].T.astype(float)));new=dict(zip(z['names'],z['ap'].T.astype(float)))
        assert np.abs(all0['FP']-new['FP']).mean()<.001
        a={**all0,**new};classes,g=np.unique(y,return_inverse=True);k=len(classes)
        w=np.random.default_rng(42).multinomial(k,np.ones(k)/k,10000);den=w@np.bincount(g)
        for key in ['both','mid_both','sketch','photo','distance']:
            if key not in new:continue
            for control in ['FP','V105','global','QprojSR','V105Global','photo','sketch','uniform','shuffled','shifted','both','distance','mid_both']:
                if key==control or control not in a:continue
                v=a[key];ref=a[control];delta=v-ref;u=np.bincount(g,weights=delta);lo,hi=np.quantile(w@u/den,[.025,.975]);loo=(u.sum()-u)/(n-np.bincount(g))
                rows.append([j,key,control,n,v.mean(),ref.mean(),delta.mean(),lo,hi,(u>0).sum(),k,loo.min(),loo.max(),(delta>=10).sum(),(delta<=-10).sum()])
                if key in ['both','mid_both'] and control in ['FP','V105','global','uniform','shuffled','photo','distance','both']: print(j,key,control,np.round(rows[-1][4:11],3),rows[-1][-2:])
    with (r/f'{tag}_paired.csv').open('w',newline='') as f:
        out=csv.writer(f);out.writerow('split method control n mAP ref delta low high wins classes loo_min loo_max up10 down10'.split());out.writerows(rows)
if __name__=='__main__':audit(sys.argv[1])

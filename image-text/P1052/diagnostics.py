"""Post-hoc strata only. Never use class names or sketch ranks in the worker."""
import csv, json, hashlib, numpy as np
from pathlib import Path as P

def analyse(k):
    a=np.load(f'p1052{k}.npz'); z=np.load(f'../P1028/p1028{k}.npz')
    y=a['y'];C=[25,21][k];r=z['out'][:,5];w=z['out'][:,8]
    assert np.array_equal(z['y'],y) and np.array_equal(w<0,r==0)
    assert np.max(abs(z['out'][:,3]-a['ap'][:,0,23]))<1e-5
    X=a['ap'][:,0].astype(float)*100
    draw=np.random.default_rng(42).integers(C,size=(10000,C))
    for tag,mask in [('all',r>=0),('first',r==1),('2-32',(r>=2)&(r<=32)),('33+',r>32),('unmapped',r==0)]:
        n=np.bincount(y[mask],minlength=C);den=n[draw].sum(1);valid=den>0
        for key,i,j in [('dot_cos',23,34),('route_word',23,16),('word_visual',23,7),('dot_centered',23,33)]:
            e=X[mask,i]-X[mask,j];s=np.bincount(y[mask],e,minlength=C)
            ci=np.percentile(s[draw].sum(1)[valid]/den[valid],[2.5,97.5])
            yield [k+1,tag,key,len(e),sum(n>0),X[mask,i].mean(),X[mask,j].mean(),e.mean(),*ci,e.sum()/len(y)]

def precision(k):
    a=np.load(f'p1052{k}.npz');b=np.load(f'round1052{k}.npz');idx=b['idx']
    assert str(b['code'])==hashlib.sha256(P('round1052.py').read_bytes()).hexdigest()
    assert str(b['sha'])==str(a['sha']) and np.array_equal(b['y'],a['y'][idx])
    X=b['ap'][:,:,:,0].astype(float);err=abs(a['ap'][idx,0][:,[23,34]]-X[:,0]);assert err.max()<1e-5,err.max()
    t=np.load(f'ties1052{k}.npz');assert str(t['code'])==hashlib.sha256(P('ties1052.py').read_bytes()).hexdigest()
    assert str(t['sha'])==str(a['sha']) and np.array_equal(t['idx'],idx)
    D=t['ap'];assert np.max(abs(D[:,0]-X[:,0]))<1e-5
    return dict(map_kd_raw=(D.mean(0)*100).tolist(),gain_kd_raw=((D[:,:,0]-D[:,:,1]).mean(0)*100).tolist(),n=len(idx),max_diff=float(err.max()),map32_64=(X.mean(0)*100).tolist(),gain=((X[:,:,0]-X[:,:,1]).mean(0)*100).tolist(),tied=b['ties'].mean(0).tolist())

if __name__=='__main__':
    with open('groups.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('ext group effect queries classes map_a map_b mean lo hi contribution'.split())
        for k in (0,1):w.writerows(analyse(k))
    P('precision.json').write_text(json.dumps([precision(k)for k in (0,1)],indent=2))

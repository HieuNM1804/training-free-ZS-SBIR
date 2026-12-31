from strokegrid_status import R,remote
import json,hashlib,sys
program='''
from pathlib import Path
import hashlib,json,numpy as np
r=Path('/content/fp80_b32/patchstudy')
f=r/f'phmax_result_{j}.npz';sha=hashlib.sha256(f.read_bytes()).hexdigest()
assert sha in (r/'phmax.log').read_text()
z=np.load(f); lock=np.load(r/f'phmax_lock_{j}.npz')
for k in lock.files:assert np.array_equal(lock[k],z[k]),k
assert hashlib.sha256(z['patch'].tobytes()).hexdigest()==str(z['sha'])
a,b=z['base'].astype(float),z['after'].astype(float);n=len(a)
assert n==[14179,12694][int(j)-1] and (z['patch']<49).all()
y=z['y'];K=len(z['classes']);cnt=np.bincount(y);assert len(cnt)==K
w=np.random.default_rng(42).multinomial(K,np.ones(K)/K,10000)
info=dict(split=j,n=n,classes=K,photo=[17100,12552][int(j)-1],ties=int(sum(z['ties']>1)),sha256=sha,patch_sha=str(z['sha']),rgb=str(z['rgb']),max_cos_err=float(z['matcherr'].max()),avg_metric_err=float(z['err'].mean()),max_metric_err=float(z['err'].max()))
for i,method in enumerate(['oracle','fp']):
    d=b[:,i,0]-a[:,i,0];s=np.bincount(y,weights=d)
    ci=np.quantile((w@s)/(w@cnt),[.025,.975]);u=z['ties']==1
    info[method]=dict(before=a[:,i].mean(0).tolist(),after=b[:,i].mean(0).tolist(),delta=d.mean(),ci=ci.tolist(),up=int(sum(d>0)),down=int(sum(d<0)),positive_classes=int(sum(s>0)),unique=[a[u,i,0].mean(),b[u,i,0].mean()],median=np.median(d))
text=json.dumps(info,allow_nan=False);print('PHMAXDATA',hashlib.sha256(text.encode()).hexdigest(),text)
'''

def collect(j):
    v=remote(f'j={j!r}\n'+program,'Photo max summary '+j)
    sha,text=v.rsplit('PHMAXDATA ',1)[-1].splitlines()[0].split(' ',1)
    assert hashlib.sha256(text.encode()).hexdigest()==sha
    info=json.loads(text);print(info,flush=True)
    dest=R/f'phmax_summary_{j}.json'; out=json.dumps(info,indent=2)
    assert not dest.exists() or dest.read_text()==out
    dest.write_text(out,encoding='utf8')
if __name__=='__main__':
    for j in (sys.argv[1] if len(sys.argv)>1 else '12'):collect(j)

"""Common functions. AP from locked indexed runs is read after all selections."""
from pathlib import Path
import time,hashlib,json,numpy as np,torch as t

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def inputs(j):
    file='selcache'+j+'.npz';photo='photo'+j+'.npy'
    for _ in range(60):
        s=Path('selcache2.log').read_text()
        if 'cached '+j in s:break
        if 'Traceback' in s:raise RuntimeError(s[-300:])
        time.sleep(5)
    assert digest(file) in s and digest(photo) in Path('gallery_fp.log').read_text()
    z=np.load(file);G=t.from_numpy(np.load(photo)).cuda().T.contiguous()
    v=t.from_numpy(z['v']).cuda();assert v.shape[1:]==(13,512)
    return v,G

def labels(j):
    z=np.load('selcache'+j+'.npz');p='pair47_'+j+'.npz';assert digest(p) in Path('pair47.log').read_text()
    rows=np.load(p);assert str(z['rgb'])==str(rows['rgb'])
    ix=np.c_[np.zeros(len(z['idx']),dtype=int),z['idx']+1]
    return tuple(np.take_along_axis(rows[k],ix,1).astype(float) for k in ('ap','pr'))+(rows['y'],z['gl'])

def ci(d,y):
    k=len(np.unique(y));w=np.random.default_rng(42).multinomial(k,np.ones(k)/k,10000)
    b=np.bincount(y,weights=d);n=np.bincount(y);a=w@b/(w@n)
    return [float(d.mean()),*np.quantile(a,[.025,.975]).tolist(),int((b>0).sum())]

def save(tag,j,results):
    out=Path(tag+'_'+j+'.json');out.write_text(json.dumps(results,allow_nan=False));print(out,digest(out),flush=True)

def init():
    np.random.seed(42);t.manual_seed(42);t.set_num_threads(1);t.set_float32_matmul_precision('highest');t.backends.cuda.matmul.allow_tf32=False
    print(t.cuda.get_device_name(),flush=True)

"""Notebook fallback, no image/weight/feature copies on disk."""
import hashlib, json, os, time, sys
from pathlib import Path
import numpy as np
import torch as t
from gallery import C,load,paths,Images,data
from ce_readouts import encode
from ce_bank import banks,IDSHA
from fp_fill_check import det,cv2
from direct_core import init,save
from importlib.metadata import version


class Sketch(Images):
    def __getitem__(self,i):
        x=super().__getitem__(i)
        return x,t.from_numpy(det(cv2.cvtColor(x.numpy(),cv2.COLOR_RGB2GRAY)))


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(v,raw):
    x=raw.permute(0,3,1,2).contiguous().float()/255
    mu,sd=[t.tensor(w,device=x.device)[:,None,None] for w in (data.CLIP_MEAN,data.CLIP_STD)]
    return encode(v,(x-mu)/sd)


@t.inference_mode()
def build(log,root,checkpoint,workers=8):
    os.environ.update(FP_ROOT=str(root),FP_CLIP=str(checkpoint))
    init()
    cv2.setNumThreads(1)
    assert digest(checkpoint)==C['checkpoint']
    start=time.monotonic()
    log('versions',t.__version__,version('torchmetrics'),version('Pillow'),t.cuda.get_device_name())
    T=banks(t.jit.load(str(checkpoint),map_location='cpu').state_dict())[0]
    v=load()
    log('text',tuple(T.shape),round(time.monotonic()-start,1))
    out={}
    for j in '12':
        split='sketchy_'+j
        _,photo,_,sketch,_=paths(split)
        meta=dict(checkpoint=C['checkpoint'],words=IDSHA,workers=workers,torch=str(t.__version__),
                  metrics=version('torchmetrics'),pillow=version('Pillow'),device=t.cuda.get_device_name())
        log(split,len(photo),len(sketch))
        for kind,ds in [('photo',Images(photo)),('sketch',Sketch(sketch))]:
            h=hashlib.sha256()
            batches=[]
            n=0
            for x in data.threaded_batches(ds,96,workers,True):
                raw=x if kind=='photo' else x[0]
                h.update(raw.numpy())
                rgb=raw.cuda(non_blocking=True)
                f,q,b,_=read(v,rgb)
                if kind=='photo':
                    batches.append((f,b))
                else:
                    g=.5*x[1].cuda(non_blocking=True)*(rgb.amin(-1)==255)
                    z=read(v,rgb.float()*(1-g[...,None]))[1]
                    batches.append((f,q,t.where((g.sum((1,2))==0)[:,None],q,z)))
                n+=len(rgb)
                if n%3072==0:log(j,kind,n,round(time.monotonic()-start,1))
            expected=C['coverage'][split][2] if kind=='photo' else json.loads(
                Path(__file__).with_name('stroke_erase_'+j+'.json').read_bytes())['sketch']
            log(kind,n,h.hexdigest(),'pixel_match',h.hexdigest()==expected)
            assert h.hexdigest()==expected
            meta[kind]=h.hexdigest()
            if kind=='photo':H,B=[t.cat(a) for a in zip(*batches)]
            else:F,Q,Z=[t.cat(a) for a in zip(*batches)]
        out[j]=(F,H,Q,B,T,Z,meta)
        log(j,'ready',round(time.monotonic()-start,1))
    return out,v


def notebook_launch(folder,action,*args):
    """Called from a notebook in a worker thread. Only small logs and reports persist."""
    import traceback
    folder=Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/(action.__name__+'.log')).open('x',encoding='utf-8') as f:
        def log(*s):print(*s,file=f,flush=True)
        try:
            r=action(log,*args)
            log('DONE')
            return r
        except Exception:
            traceback.print_exc(file=f)
            raise


def write_report(folder,key,j,obj,log):
    path=Path(folder)/(key+'_'+j+'.json')
    with path.open('x',encoding='utf-8',newline='\n') as h:
        json.dump(obj,h,allow_nan=False,indent=2)
        h.write('\n')
    log(path.name,digest(path))

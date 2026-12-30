from pathlib import Path as P
import sys,os,time,json,hashlib,re
root=P(__file__).resolve().parent
sys.path[:0]=[str(root/'audit'),str(root)]
from guard import deny_ipc
import ctypes as c, socket, errno
# Allow CUDA local driver IPC at startup. Refuse creation of IP sockets in parent and children.
def offline():
    sec=c.CDLL('libseccomp.so.2');sec.seccomp_init.restype=c.c_void_p
    ctx=c.c_void_p(sec.seccomp_init(0x7fff0000));assert ctx
    class Cmp(c.Structure):
        _fields_=[('arg',c.c_uint),('op',c.c_uint),('a',c.c_uint64),('b',c.c_uint64)]
    for domain in (socket.AF_INET,socket.AF_INET6):
        assert sec.seccomp_rule_add_array(ctx,0x50000|errno.EACCES,sec.seccomp_syscall_resolve_name(b'socket'),1,c.byref(Cmp(0,4,domain,0)))==0
    assert sec.seccomp_load(ctx)==0
    sec.seccomp_release(ctx)
    for domain in (socket.AF_INET,socket.AF_INET6):
        try:socket.socket(domain)
        except PermissionError:continue
        raise RuntimeError('offline restriction not applied')
    return ['AF_INET','AF_INET6']
blocked_net=offline()
from launch import manifest,stage,launch,SHA
from experiments.one_sketch import evaluate as e
from experiments.one_sketch.strict86 import measure
import probe as audit
np,t=e.np,e.torch
t.set_num_threads(1)
part=int(sys.argv[1]); assert part in (1,2)
out=root.parent/f'split{part}'
out.mkdir()
lock=json.loads((root/'lock92.json').read_bytes());assert manifest(root)==lock
names=sorted(e.data.UNSEEN_CLASSES[f'sketchy_{part}'])
photos,queries=[sorted(map(P,e.data.collect_paths(e.INPUT,names,k)[0])) for k in ('photo','sketch')]
assert (len(names),len(photos),len(queries))==[(25,17100,14179),(21,12552,12694)][part-1]
if part==1: assert (photos,queries)==e.ext1_paths(names,True)
ids=lambda ps:[p.relative_to(e.INPUT).as_posix() for p in ps]
rng=np.random.default_rng(42)
pilot=json.loads((root/f'pilot{part}.json').read_bytes())
pre=np.array(pilot['selected']);selected=pre
assert len(selected)==12*len(names) and len(np.unique(selected))==len(selected)
phmap={(p.parent.name,p.stem):i for i,p in enumerate(photos)}
assert len(phmap)==len(photos)
src=np.array([phmap[x.parent.name,re.sub(r'-[0-9]+$','',x.stem)] for x in queries])
extra=[]
for name in names:
 group=[i for i,x in enumerate(queries) if x.parent.name==name]
 keep=np.setdiff1d(np.unique(src[group]),src[pre]); assert len(keep)>=28
 for j in rng.choice(keep,28,replace=False):extra.append(rng.choice(np.where(src==j)[0]))
selected=np.r_[pre,extra];sources=src[selected];assert len(set(sources))==len(selected)
info=dict(names=names,nphoto=len(photos),nquery=len(queries),seed=42,selected=selected.tolist(),denied=blocked_net,torch=t.__version__,numpy=np.__version__,ids_sha=[e.digest('\n'.join(ids(ls)).encode()) for ls in (photos,queries)],config=e.digest((root/'lock92.json').read_bytes()))
assert pilot['ids_sha']==info['ids_sha']
e.save(out/'check.json',info)
print('coverage',part,len(selected),flush=True)
proof=out/'proof';proof.mkdir()
if part==2:
    e.ext1_paths=lambda n,full:(photos,queries)
    e.COVERAGE={'sketch':12694,'photo':12552}
audit.run(root,lock,proof)
print('audit ok',flush=True)

from experiments.one_sketch.path_pairs import source_scores
from collections import defaultdict
from importlib.metadata import version

rec=defaultdict(list)
start=time.monotonic()
blocked=[e.INPUT/'sketch',e.INPUT,out/'check.json',root/'tf_sbir/data.py',root/'run.py']
modes=stage(root,out/'code',lock)
assert modes==['CLIP', 'FP', 'AR', 'P376', 'cls01', 'cls02', 'cls03', 'cls04', 'cls05', 'cls06', 'cls07', 'cls08', 'cls09', 'cls10', 'cls11', 'cls12', 'patch01', 'patch02', 'patch03', 'patch04', 'patch05', 'patch06', 'patch07', 'patch08', 'patch09', 'patch10', 'patch11', 'patch12', 'preMLP11', 'preMLP12']
n=len(photos);m=len(modes)
with (out/'worker.stderr').open('xb') as err, launch(out/'code',out/'tmp',err,blocked) as (w,guard):
    ready,gh=e.index(w,photos)
    assert gh==pilot['rgb']
    assert ready['modes']==modes and ready['checkpoint']==SHA
    e.save(out/'index.json',dict(ready=ready,rgb=gh,guard=guard,torchmetrics=version('torchmetrics'),fields=e.FIELDS))
    print('index ready',gh,ready['seconds'],flush=True)
    gallery=t.tensor([names.index(p.parent.name) for p in photos])
    V=[];S=[];AP=[];Y=[];DT=[]
    for j,qi in enumerate(selected):
        scores,dt=e.request(w,queries[qi],(m,n))
        vec=np.frombuffer(w.stdout.read(4*512*4),dtype='<f4').reshape(4,512).copy()
        y=names.index(queries[qi].parent.name)
        AP.append(e.evaluate(scores,y,gallery));Y.append(y);DT.append(dt)
        S.append(scores.numpy()[:,sources]);V.append(vec)
        if (j+1)%100==0:print('sealed',j+1,flush=True)
    w.stdin.close();assert w.wait(timeout=40)==0
np.savez(out/'frozen.npz',scores=S,V=V,y=Y,ap=AP,idx=selected,src=sources,dt=DT)
print('locked',flush=True)
dest=out/f'{len(Y):05}.npz'
np.savez_compressed(dest,idx=selected,src=sources,y=Y,ap=AP,dt=DT,modes=modes)
e.save(dest.with_suffix('.json'),dict(n=len(Y),sha=e.digest(dest.read_bytes()),input_sha=e.digest((out/'frozen.npz').read_bytes())))
e.save(out/'done.json',dict(n=len(Y),part=part))
print('complete',flush=True)

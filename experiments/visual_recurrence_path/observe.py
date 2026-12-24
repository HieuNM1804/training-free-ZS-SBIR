import os,sys,ctypes as c,json,hashlib,time
from pathlib import Path
lib=c.CDLL('libseccomp.so.2');lib.seccomp_init.restype=c.c_void_p
ctx=c.c_void_p(lib.seccomp_init(0x7fff0000))
for n in [b'connect',b'sendto',b'sendmsg',b'sendmmsg']:
 assert lib.seccomp_rule_add(ctx,0x5000d,lib.seccomp_syscall_resolve_name(n),0)==0
assert lib.seccomp_load(ctx)==0
start=time.monotonic();i=int(os.environ['CUDA_VISIBLE_DEVICES']);root=Path('/kaggle/working/visual109')/str(i)/'image'
rd=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
cfg=rd(Path('../lock.json'));old=root/'full';sys.path[:0]=[str(root),str(root/'audit')]
assert sha(old/'paired.npz')==cfg['hash'][i];assert rd(root/'lock92.json')==cfg['files']
from launch import stage,launch,SHA
from experiments.one_sketch import evaluate as e
np,t=e.np,e.torch;t.set_num_threads(1);names=sorted(e.data.UNSEEN_CLASSES['sketchy_1']);photos,paths=e.ext1_paths(names,True);paths=paths[i::2]
g=np.array([names.index(x.parent.name) for x in photos]);dest=Path('clean').resolve();m=stage(root,dest,cfg['files']);assert m==list(e.MODES)
z=dict(np.load(old/'paired.npz',allow_pickle=False));assert z['modes'].tolist()==m
assert [x.relative_to(e.INPUT).as_posix() for x in paths]==z['sketches'].tolist()
n=len(g);L=np.zeros((16,25,n));W=np.zeros_like(L,dtype=np.int32);err=0.;blocked=[e.INPUT/'sketch',e.INPUT,old/'paired.npz',root/'tf_sbir/data.py']
with open('err','xb') as sink,launch(dest,Path('temp').resolve(),sink,blocked) as (w,proof):
 a,h=e.index(w,photos);assert a['checkpoint']==SHA and h==cfg['gallery'] and a['modes']==m
 for j,path in enumerate(paths):
  raw,_=e.request(w,path,(len(m),n));y=z['class_ids'][j];assert y==names.index(path.parent.name)
  if j==0:
   for k in range(16):assert e.digest(raw[k].numpy().tobytes())==rd(old/'first.json')[m[k]]['score_sha256']
  scores=raw[:16];idx=e.ranked(scores,n).numpy();top=e.ranked(scores,200).numpy();rel=g==y;r=rel[idx]
  loss=np.cumsum((r/np.arange(1,n+1)/rel.sum())[:,::-1],axis=1)[:,::-1]*(~r)
  yloss=1-loss.sum(1);err=max(float(np.max(abs(yloss-z['ap_all'][j,:16]))),err);assert err<1e-6
  assert np.array_equal(rel[top].sum(1),z['hits200'][j,:16]);rows=np.arange(16)[:,None]
  L[rows,y,idx]+=loss;W[rows,y,top]+=(~rel[top]);del scores,raw
  if (j+1)%500==0:print('OK',j+1,flush=True)
 w.stdin.close();assert w.wait(timeout=60)==0
np.savez_compressed('obs.npz',L=L,W=W,g=g,counts=np.bincount(z['class_ids']))
Path('done.json').write_text(json.dumps(dict(n=len(paths),err=err,modes=m[:16],sha=sha(Path('obs.npz')),guard=proof['checks'],sec=time.monotonic()-start)))

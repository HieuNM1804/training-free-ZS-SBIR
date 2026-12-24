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
import re
idx0={(q.parent.name,q.stem):j for j,q in enumerate(photos)};assert len(idx0)==len(g)==17100
full=sorted(e.data.UNSEEN_CLASSES['sketchy_1']);assert full==names
counts=np.bincount([names.index(k.parent.name) for k in e.ext1_paths(names,True)[1]]);assert counts.sum()==14179
def coeff(order,rel):
 y=rel[order];r=np.arange(1,n+1);R=rel.sum()
 # Each positive gets its earlier negatives. Each negative pays for all later positives.
 out=np.where(y,(r-y.cumsum(1))/(R*r),-((y/(R*r))[:,::-1].cumsum(1))[:,::-1]);d=np.empty_like(out);d[np.arange(len(order))[:,None],order]=out
 assert np.max(abs(d.sum(1)))<1.e-12
 return d
for k in range(12):
 n=33;rg=np.random.default_rng(k);mask=rg.random(n)<.40;order=np.stack([rg.permutation(n) for j in range(3)]);slow=np.zeros_like(order,dtype=float)
 for j,line in enumerate(order):
  for r,p in enumerate(line):
   if mask[p]:
    for q in line[:r]:
     if not mask[q]:slow[j,p]+=1/((r+1)*mask.sum());slow[j,q]-=1/((r+1)*mask.sum())
 np.testing.assert_allclose(coeff(order,mask),slow,atol=1.e-14)
print('coeff ok',flush=True)
cols=[0,1,4,6,7];n=len(g);err=0.;hist=[];blocked=[e.INPUT/'sketch',e.INPUT,old/'paired.npz',root/'tf_sbir/data.py']
assert [m[k] for k in cols]==['CLIP','FP','NP','Qfix','Pfix']
import shutil
assert shutil.disk_usage('.').free>8*10**9
ranks=np.lib.format.open_memmap('rank.npy',mode='w+',shape=(len(paths),5,n),dtype=np.uint16)
with open('sort_key.bin','xb') as key, open('err','xb') as sink,launch(dest,Path('temp').resolve(),sink,blocked) as (w,proof):
 meta,h=e.index(w,photos);assert meta['checkpoint']==SHA and h==cfg['gallery'] and meta['modes']==m
 for j,path in enumerate(paths):
  raw,_=e.request(w,path,(len(m),n));y=int(z['class_ids'][j]);assert y==names.index(path.parent.name)
  if j==0:
   for k in range(16):assert e.digest(raw[k].numpy().tobytes())==rd(old/'first.json')[m[k]]['score_sha256']
  s=raw[cols];idx=e.ranked(s,n).numpy();top=e.ranked(s,200).numpy();rel=g==y
  assert np.array_equal(rel[top].sum(1),z['hits200'][j,cols])
  cf=coeff(idx,rel);ap=1-cf[:,rel].sum(1);err=max(err,float(np.max(abs(ap-z['ap_all'][j,cols]))));assert err<1e-6
  source=idx0[(path.parent.name,re.sub(r'-[0-9]+$','',path.stem))];assert rel[source]
  ranks[j]=idx.argsort(1)+1
  ((s+1.)*.5).clamp(t.finfo(s.dtype).eps,1.).numpy().tofile(key)
  sets=[set(r[rel[r]]) for r in top];changes=[[len(a-sets[2]),len(sets[2]-a)] for a in sets]
  hist.append([y,source,*ap,*np.ravel(changes)]);del s,raw
  if j%1000==0:print('PASS',j,err,flush=True)
 w.stdin.close();assert w.wait(timeout=60)==0
ranks.flush();del ranks
def digest(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<22),b''):h.update(b)
 return h.hexdigest()
np.savez_compressed('obs.npz',hist=np.array(hist),g=g)
Path('done.json').write_text(json.dumps(dict(n=len(paths),err=err,sha=sha(Path('obs.npz')),rank=digest('rank.npy'),score=digest('sort_key.bin'),guard=proof['checks'],sec=time.monotonic()-start)))

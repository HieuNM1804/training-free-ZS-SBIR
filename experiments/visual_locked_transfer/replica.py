"""Post-score reproducibility audit of P117. No choice of input from scores."""
import sys,json,os,hashlib,platform
from pathlib import Path
from importlib.metadata import version
H='5beec2b1817b168615312d55455c33e0ef7cdf5edefbc60969ed1a991f09250a'
read=lambda p: json.loads(Path(p).read_bytes())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha('lock.json')==H
l=read('lock.json');c=l['inventory'];assert all(sha(k)==v for k,v in l['files'].items())
assert platform.python_version()==c['python'] and all(version(k)==v for k,v in c['versions'].items())
assert sha('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt')==c['ck']
root=Path('image').resolve();sys.path[:0]=[str(root),str(root/'audit')]
from experiments.one_sketch import evaluate as e
from launch import stage,launch,SHA
from ranks import compare
np,t=e.np,e.torch;t.set_num_threads(1)
names=sorted(e.data.UNSEEN_CLASSES[e.SPLIT]);assert names==e.INV['classes']
def files(role):
 a=[Path(x) for x in e.data.collect_paths(e.INPUT,names,role)[0]]
 assert [len(a),e.digest(chr(10).join(k.relative_to(e.INPUT).as_posix() for k in a).encode())]==e.INV[role]
 return a
p=files('photo');q=files('sketch');qs={'A':q[0],'B':next(a for a in q if a.parent!=q[0].parent)}
g=t.tensor([names.index(a.parent.name) for a in p]);ids=np.arange(len(p));dest=Path('guarded').resolve()
modes=stage(root,dest,read(root/'lock92.json'));assert modes==l['modes']
blocked=[e.INPUT/'sketch',e.INPUT,Path('lock.json').resolve(),root/'tf_sbir/data.py']
result={'lock':H,'split':e.SPLIT,'modes':modes,'probes':[],'rgb':[]};ref={}
for i,(ix,s) in enumerate([(ids,'ABA'),(ids,'BA'),(ids[::-1].copy(),'A'),(ids[::2],'A')]):
 with open(f'{i}.stderr','xb') as err,launch(dest,Path(f'tmp{i}').resolve(),err,blocked) as (w,proof):
  a,h=e.index(w,[p[j] for j in ix]);result['rgb'].append(h)
  assert a['modes']==modes and a['checkpoint']==SHA and a['photos']==len(ix)
  if i==1:assert h==result['rgb'][0]
  for j,key in enumerate(s):
   x,sec=e.request(w,qs[key],(len(modes),len(ix)))
   check=compare(e,x,ref.setdefault(key,x),ix,names.index(qs[key].parent.name),g,modes,i<2)
   result['probes'].append(dict(case=i,j=j,key=key,n=len(ix),checks=check,pid=w.pid,proof=proof['checks']))
  e.send(w,bytes(2*e.RGB_BYTES));assert w.stdout.read(7)==b'REJECT\n'
  w.stdin.close();assert w.wait(timeout=60)==0
  print(i,'verified',len(ix),flush=True)
rows=[m for t0 in result['probes'] for m in t0['checks'].values()]
result.update(numeric_and_fixed=all(m['passed'] for m in rows),exact=all(m[r]['exact'] for m in rows for r in ['native','aligned']))
e.save(Path('replica.json'),result)

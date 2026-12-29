from experiments.one_sketch.evaluate import INPUT, data,Photos,torch
from pathlib import Path
import numpy as np,sys,subprocess as sp,json,hashlib,time
k=int(sys.argv[1]);base=Path(__file__).resolve().parent
ms=json.loads((base/'expected.json').read_text());cs=data.UNSEEN_CLASSES
get=lambda mode,cl:sorted(map(Path,data.collect_paths(INPUT,cl,mode)[0]))
def ident(paths):return hashlib.sha256('\n'.join(p.relative_to(INPUT).as_posix() for p in paths).encode()).hexdigest()
def sha(p):return hashlib.sha256(p.read_bytes()).digest()
def src(f):return f.parent.name,f.stem.rsplit('-',1)[0]
old=set();bank={};Q=[]
for j,m in enumerate(ms):
 classes=sorted(cs['sketchy_'+str(j+1)]);q=get('sketch',classes);p=get('photo',classes);assert ident(q)==m['qsha'] and ident(p)==m['psha'];Q.append(q);old.update(q[i]for i in m['idx']);bank.update({(f.parent.name,f.stem):f for f in p})
classes=sorted(cs['sketchy_'+str(k+1)]);m=ms[k];prev={src(f) for f in old};ps={sha(bank[i]) for i in prev if i in bank};qs={sha(f)for f in old}
hold=[];seen=set();missing=set();t0=time.time()
for i in sorted(range(len(Q[k])),key=lambda j:hashlib.sha256(('720:'+Q[k][j].parent.name+'/'+Q[k][j].name).encode()).digest()):
 f=Q[k][i];s=src(f)
 if s in prev or s in seen:continue
 if s not in bank:missing.add(s);continue
 a=sha(bank[s]);b=sha(f)
 if a in ps or b in qs:continue
 hold.append(i);seen.add(s);ps.add(a);qs.add(b)
sel=[Q[k][i] for i in sorted(hold)];y=np.array([classes.index(f.parent.name)for f in sel]);print('new per class',len(sel),np.bincount(y),'missing',len(missing),'old',len(old),flush=True);assert len(np.unique(y))==len(classes) and not set(hold)&set(m['idx'])
cmd=[sys.executable,'-Bu','-m','experiments.one_sketch.abd',str(len(sel)),'0','90','48']
torch.set_num_threads(1)
with sp.Popen(cmd,cwd=base,stdin=sp.PIPE,stdout=sp.PIPE)as w,open('q720.bin','xb')as out:
 c=json.loads(w.stdout.readline());assert c['sha']==m['model'];checksum=hashlib.sha256()
 for j,x in enumerate(data.threaded_batches(Photos(sel),1,6,False)):
  w.stdin.write(memoryview(x.numpy()).cast('B'));w.stdin.flush();raw=w.stdout.read(4*4*512);assert len(raw)==8192;out.write(raw);checksum.update(raw)
  if j%500==0:print(j,round(time.time()-t0,2),flush=True)
 assert w.wait()==0 and j+1==len(y)
np.savez_compressed('fresh.npz',y=y,idx=sorted(hold),model=m['model'],h=checksum.hexdigest(),ident=ident(sel),nold=len(old),excluded=len(prev),sources=len(seen),overlap=len(prev&seen),missing=len(missing),ng=len(bank),classes=classes);print('done')

from audit import *
from kernel import SketchKernel
import subprocess,base64,time
with SketchKernel() as k:
 for j in range(2):
  t=np.load(A.parent/f'P478/top{j}.npz');s=np.load(A.parent/f'P291/source{j}.npz');src=s['src'];r=s['q'];ii=np.flatnonzero(r>512);assert np.array_equal(s['y'],np.load(A.parent/f'P301/{j}.npz')['y']) and (src>=0).all()
  alt=np.full((len(ii),np.bincount(src).max()),-1,dtype='<i2')
  for z,i in enumerate(ii):
   u=np.flatnonzero(src==src[i]);assert np.all(s['y'][u]==s['y'][i]);alt[z,:len(u)]=np.r_[i,u[u!=i]]
  p=A/f'ids{j}.npz';np.savez_compressed(p,idx=ii.astype('<i2'),alt=alt,qsha=t['qsha']);print(j,alt.shape,p.stat().st_size,flush=True)
  print(k.run(f'''d=Path('/kaggle/working/wrong308a/{j}');p=d/'siblings479.npz';b=base64.b64decode('{base64.b64encode(p.read_bytes()).decode()}');assert hashlib.sha256(b).hexdigest()=='{sha(p)}';assert (d/'p478.npz').is_file() and (not p.exists() or p.read_bytes()==b);p.write_bytes(b);print(p.name,len(b))'''))
 states=json.loads(k.run('''print(json.dumps([[(p/'factor479.log').exists(),(p/'p479.npz').exists()]for p in [Path('wrong308a',i)for i in '01']]))'''));print(states)
if not any(map(any,states)):
 (A/'locked.json').write_text(json.dumps({p.name:sha(p) for p in A.iterdir() if p.name!='locked.json' and p.is_file()},indent=2));subprocess.run([sys.executable,'-Bu','run.py','launch'],check=True);time.sleep(3)
subprocess.run([sys.executable,'-Bu','run.py','check'],check=True)

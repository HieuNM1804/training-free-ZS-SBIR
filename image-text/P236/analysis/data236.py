from access import *
import csv
T=['Route','noMLP','noBias','onlyCLS_patch','noCLS','patch_bias','noCLS_bias','patch','sketch','patch_sketch','photo']
M=['CLIP','VRoute','VnoMLP','VnoBias','VnoCLS','Vpatch']+[m+t for m in ['D','C'] for t in T]
def read(k):
 p=R/str(k);md=json.loads((p/'done.json').read_text());names=md['names'];h=json.loads((p/'segments.json').read_text());items=[]
 for j,(_,digest,_) in enumerate(h):
  f=p/f'{j:02d}.npz';assert sha(f.read_bytes())==digest
  with np.load(f)as z:items.append(dict(z))
 X,y,ids,top=[np.concatenate([i[l]for i in items])for l in ['x','y','ids','top']]
 assert X.shape==(md['nq'],28,5) and np.isfinite(X).all() and np.allclose(X[:,:,3]*200,X[:,:,4],atol=.001)
 assert ids.max()<32875 and top.max()<md['n']
 if k==0:
  old=json.loads((D/'P235/done.json').read_text());assert all(md[l]==old[l] for l in ['gallery','qsha','model'])
  assert abs(100*X[:,6,0].astype(float).mean()-76.72126)<.0005
 vocab=words();targets=np.array([vocab.index(x)if x in vocab else -1 for x in names])[y];valid=targets>=0
 hit=(ids==targets[:,None,None]).any(2);return names,y,X.astype(float),hit,valid,ids,top
if __name__=='__main__':
 print(time.ctime(),state());print([len(list((R/str(k)).glob('*.npz')))for k in [0,1]])
 print(remote("print(sp.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader']).decode());print([(p.name,p.stat().st_size)for p in Path('/kaggle/working').glob('cause236*/*/part00250.npz')]);print(sp.check_output(['ps','-o','pid,etime,time,stat,wchan,comm','-C','python3'],text=True)[-850:])"));print([x for x in Path('GOAL.md').read_text('utf8').splitlines() if 'm?i sketch v?' in x][:1]);print([(x.name,x.stat().st_size) for x in R.glob('*')]);

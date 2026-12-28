from access import *
R=R/'linear';R.mkdir(exist_ok=True);paths=[job+'s/0',job+'s/1']
def state():
 return remote(f"print(json.dumps([(len(list(Path(d).glob('part*.npz'))),(Path(d)/'log').read_text()[-480:]) for d in {paths!r}]))")
import re
# Fetch parts independently after evaluation, verify checksums and resume safely.
def collect_pieces(k,stop):
 folder=R/str(k);folder.mkdir(exist_ok=True)
 src=paths[k];todo=[j for j in range(stop) if not (folder/f'{j:02d}.npz').exists()]
 if not todo:return
 s=remote(f"q236files=sorted(Path('{src}').glob('part*.npz'));print(json.dumps([(f.name,hashlib.sha256(f.read_bytes()).hexdigest(),f.stat().st_size)for f in q236files]))");meta=json.loads(s);(folder/'segments.json').write_text(s)
 for j in todo:
  name,h,n=meta[j];assert int(name[4:-4])==min((j+1)*250,[14179,12694][k]);f=folder/f'{j:02d}.npz';file=src+'/'+name
  try:
   raw=remote(f"print(base64.b64encode(Path('{file}').read_bytes()).decode())");b=base64.b64decode(raw.strip(),validate=True);assert sha(b)==h;f.write_bytes(b)
  except Exception as e:
   print('split fetch',k,j,str(e)[:100]);get(file,f)
  assert sha(f.read_bytes())==h
if __name__=='__main__':
 for _ in range(150):
  ss=json.loads(state());print(time.ctime(),[(a,b[-120:])for a,b in ss],flush=True)
  for k,(n,tail) in enumerate(ss):
   if 'Error' in tail:raise RuntimeError(tail)
   collect_pieces(k,n)
   if n==[57,51][k] and not (R/str(k)/'done.json').exists():
    if remote(f"print(Path('{paths[k]}/done.json').exists())").strip()=='True':get(paths[k]+'/done.json',R/str(k)/'done.json')
  if all((R/str(k)/'done.json').exists()for k in [0,1]):break
  time.sleep(40)

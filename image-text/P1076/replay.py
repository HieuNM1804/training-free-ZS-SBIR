from pathlib import Path
import zipfile,io,numpy as np,hashlib,json
for i,n in ((1,300),(2,252)):
 def read(run):
  with zipfile.ZipFile(f'ph1076{run}-{i}.zip') as z:
   f=f'split{i}/{n:05}';raw=z.read(f+'.npz');assert hashlib.sha256(raw).hexdigest()==json.loads(z.read(f+'.json'))['sha']
   print(i,run,'id differences',sum(z.read(x).count(b'ID disagreement') for x in z.namelist() if x.endswith('.stderr')))
   return dict(np.load(io.BytesIO(raw)))
 a,b=read('a'),read('b');print(i,'metrics',b['metrics'].shape,'max delta',abs(a['metrics']-b['metrics']).max()); print('changed fields',[k for k in a if not np.array_equal(a[k],b[k])]);assert np.array_equal(a['metrics'],b['metrics']) and np.array_equal(a['full_sha'],b['full_sha'])

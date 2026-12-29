from pathlib import Path
import numpy as np,hashlib,base64,json,csv,importlib.util
exec(Path('../P805/build.py').read_text().split('names=json')[0]);s=Path('../P575/experiments/one_sketch/paths.py').read_text();exec('\n'.join(l for l in s.splitlines() if l.startswith(('IDBITS=','IDSHA='))));I=np.flatnonzero(np.unpackbits(np.frombuffer(base64.b64decode(IDBITS),np.uint8))).astype('<i4');assert hashlib.sha256(I.tobytes()).hexdigest()==IDSHA
words=[tok.decode([int(i)]).lower().strip() for i in I]
def read(folder,name):
 p=Path('../P'+str(folder));f=p/name;m=p/'manifest.json'
 if m.exists():
  D=json.loads(m.read_text('utf-8-sig'));assert hashlib.sha256(f.read_bytes()).hexdigest()==D.get('sha256',D)[name]
 return np.load(f)
def data(k):
 a=read(808,f'p813{k}.npz');b=read(808,f'p825{k}.npz');g=read(437,f'{k}.npz');p=read(302,f'{k}.npz');y=b['y'].repeat(2);ix=b['ids'].ravel();labels=b['detail'][:,4].astype(int);T=a['checks'][:,32:64].astype(int);assert np.array_equal(a['ids'],b['ids']) and np.array_equal(p['y'][ix],y) and np.array_equal(labels,g['w'][ix]) and g['qsha']==a['proof'][0];return T,y,labels,b['detail'][:,5].astype(bool),p['ap'].astype(float)*100,g['near'].astype(int)

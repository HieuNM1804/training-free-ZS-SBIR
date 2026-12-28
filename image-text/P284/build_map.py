from pathlib import Path
import numpy as np
A=Path(__file__).resolve().parent
import runpy,base64,importlib.util,collections
cp=Path(importlib.util.find_spec('clip').origin).parent
T=runpy.run_path(str(cp/'simple_tokenizer.py'))['SimpleTokenizer']()
ids=np.flatnonzero(np.unpackbits(np.frombuffer(base64.b64decode((A/'paths.py').read_text().split("IDBITS='")[1].split("'")[0]),np.uint8)))
text=np.array([T.decode([int(i)]).strip() for i in ids]);assert len(text)==32875
ix={w:i for i,w in enumerate(text)}
def plural(w):
 if w.endswith('y') and len(w)>1 and w[-2]not in 'aeiou':return w[:-1]+'ies'
 return w+('es' if w.endswith(('s','x','z','ch','sh'))else 's')
pairs=[(i,ix[plural(w)]) for i,w in enumerate(text) if plural(w) in ix];group=np.zeros(len(text),bool);group[np.array(pairs).reshape(-1)]=True
cnt=np.bincount(np.ravel(pairs));ids=np.array([(i,j)for i,j in pairs if cnt[i]==cnt[j]==1],dtype='<i4');print('pairs',ids.shape);(A/'map.txt').write_text(base64.b64encode(ids.tobytes()).decode())
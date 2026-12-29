import json,importlib.util,numpy as np
from pathlib import Path
exec(Path('../P805/build.py').read_text().split('names=')[0]);bank=json.loads(Path('../P805/bank.json').read_text());new={};arr=[];I=[];keys=json.loads(Path('../P717/names.json').read_text())
for w,n,d in [('parrot','bird','has a curved beak'),('snail','animal','has a spiral shell'),('window','opening','has a square frame')]:
 I.append(keys.index(w));new[w]=[]
 for side in bank[w]:
  v=[side[0]+' the '+u+' '+detail+'.' for u in (n,w)for detail in ('is the main subject',d)];new[w].append(v);print(w,[len(tok.encode(x))for x in v]);arr.extend([[49406]+tok.encode(x)+[49407]+[0]*(20-len(tok.encode(x)))for x in v])
Path('words.json').write_text(json.dumps(new,indent=1));Path('init.txt').write_text(f'I={I}\narr={arr}\n')
for k in range(2):
 a=np.load(f'../P805/p806{k}.npz');b=np.load(f'../P805/p805{k}.npz');assert not set(a['idx']).intersection(b['idx']);np.savez_compressed('rows%d.npz'%k,idx=a['idx'],y=a['y'])

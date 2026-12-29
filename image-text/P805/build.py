from pathlib import Path
import numpy as np, importlib.util,json,sys,hashlib
fn=Path(importlib.util.find_spec('clip').origin).parent/'simple_tokenizer.py'
spec=importlib.util.spec_from_file_location('bpe',fn);s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s);tok=s.SimpleTokenizer()
names=json.loads(Path('../P717/names.json').read_text());old=json.loads(Path('../P720/prompts.json').read_text());lex={}
for line in Path('text.psv').read_text().splitlines():
 w,d=line.split('|');g={5:'a thing with familiar features',6:'an object with a familiar appearance',7:'a thing with a very familiar shape'}[len(tok.encode(d))]
 lex[w]=[]
 for u,l,*_ in old[w]:
  v=[u[:-1]+p+' '+a+'.' for a in (d,g)for p in (',','.')];assert len(set(len(tok.encode(x))for x in v))==1
  lex[w].append([u,l]+v)
Path('bank.json').write_text(json.dumps(lex,indent=1));I=[names.index(x)for x in lex];arr=[]
for groups in lex.values():
 for g in groups:
  for x in g:
   ids=[49406]+tok.encode(x)+[49407];assert len(ids)<=22;arr.append(ids+[0]*(22-len(ids)))
X=np.array(arr).reshape(8,2,6,22);prior=np.load('../P717/ids.npz');assert np.array_equal(X[:,:,:2].transpose(1,2,0,3).reshape(4,8,22),prior['ids'][[0,1,-4,-3]][:,I]);print(I)
f=Path('freeze.json');ch=json.loads(f.read_text()) if len(sys.argv)>1 else None
init=f'I={I}\narr={arr}\nchoices={ch}\n'
src=Path('../P720/base.py').read_text();src=src[:src.index('D2=')].replace('k=int(sys.argv[1])','k=int(sys.argv[1])').replace("cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N",'N=int(sys.argv[3])').replace("cache['sha']==meta['model']",'CHECKPOINT_SHA').replace('from b1_717 import rebuild,query','from experiments.one_sketch.worker import CHECKPOINT_SHA,restrict')
src=src.replace("D=np.load(root/'ids717.npz')",f"assert hashlib.sha256((root/'ids717.npz').read_bytes()).hexdigest()=='{hashlib.sha256(Path('../P717/ids.npz').read_bytes()).hexdigest()}'\nD=np.load(root/'ids717.npz')")
body=Path('run.py').read_text().replace('# ENCODE','\n'.join(' '+l for l in src.splitlines()))
Path('p806.py' if ch else 'p805.py').write_text(init+body)

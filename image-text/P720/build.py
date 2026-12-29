import json,numpy as np,importlib.util,sys,hashlib,csv
from pathlib import Path
fn=Path(importlib.util.find_spec('clip').origin).parent/'simple_tokenizer.py';spec=importlib.util.spec_from_file_location('bpe',fn);s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s);tok=s.SimpleTokenizer()
R=Path('../P717');w=json.loads((R/'names.json').read_text());old=[x for l in (R/'cues.txt').read_text().splitlines() for x in l.split('|')[1:]]
target=set(r['name'].replace('_',' ') for r in csv.DictReader(open(R/'byclass718.csv')) if r['domain']=='q' and float(r['specificAP'])<float(r['shortAP']))
words=[];texts=[];ids=[]
for row in Path('cues.psv').read_text().splitlines():
 a,b,c,d=row.split('|');i=w.index(a);words.append(a);t=[[f'{p} {x}.'for x in [a,a+' with '+old[i],a+' with '+b,a+' with '+c,c+', '+a,a+', '+d]] for p in ['a drawing of a','a photo of the']];t[0][4]='a drawing of '+c+', '+a+'.';t[1][4]='a photo of '+c+', '+a+'.';texts.append(t)
 ids.append([[[49406]+tok.encode(x)+[49407]for x in g]for g in t])
assert set(words)==target and len(words)==len(target)==19, (target-set(words),set(words)-target)
n=max(len(v)for r in ids for g in r for v in g);n=max(n,22);print(n);T=np.zeros((19,2,6,n),np.uint16)
for j,r in enumerate(ids):
 for l,g in enumerate(r):
  for k,v in enumerate(g):T[j,l,k,:len(v)]=v
I=[w.index(a) for a in words];O=np.load(R/'ids.npz');assert np.array_equal(T[:,:,:2,:22].transpose(1,2,0,3).reshape(4,19,22),O['ids'][[0,1,-4,-3]][:,I]);np.savez_compressed('ids.npz',ids=T,index=I);Path('prompts.json').write_text(json.dumps(dict(zip(words,texts)),indent=1))

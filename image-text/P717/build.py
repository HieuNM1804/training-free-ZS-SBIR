import json,numpy as np,importlib.util,sys,hashlib
from pathlib import Path
fn=Path(importlib.util.find_spec('clip').origin).parent/'simple_tokenizer.py';spec=importlib.util.spec_from_file_location('bpe',fn);s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s);tok=s.SimpleTokenizer()
w=json.load(open('names.json'));assert w==json.load(open('public.json')) and len(set(w))==601
c=[]
for l in Path('cues.txt').read_text().splitlines():
 i,*a=l.split('|');assert len(c)+1==int(i);c.extend(a)
assert len(set(c))==len(c)==601
length=np.array([len(tok.encode('with '+v+'.')) for v in c]);perm=np.arange(len(w));rng=np.random.default_rng(42)
for m in np.unique(length):
 i=rng.permutation(np.nonzero(length==m)[0]);perm[i]=np.roll(i,1)
left=np.where(perm==np.arange(len(w)))[0]
if len(left)==1:left=np.append(left,np.argsort(abs(length-length[left]))[1]);
perm[left]=np.roll(perm[left],1);assert np.all(perm!=np.arange(len(w))) and len(set(perm))==601
print('unmatched lengths',left, np.count_nonzero(length!=length[perm]))
generic='its typical shape and visible features';forms=[' '.join(x.split()) for x in ['a '+style+' of '+a for style in ('drawing','sketch') for a in ('a','the','')]]+['a photo of the'];X=[];keys=[]
for j,prefix in enumerate(forms):
 for arm in (['short','specific','shuffle','generic'] if j in (0,6) else ['short','specific']):
  keys.append(str(j)+arm);ids=[]
  for i,x in enumerate(w):
   suffix={'short':'','specific':' with '+c[i],'shuffle':' with '+c[perm[i]],'generic':' with '+generic}[arm]
   ids.append([49406,*tok.encode(prefix+' '+x+suffix+'.'),49407])
  X.append(ids)
n=max(len(x)for v in X for x in v);assert n<=77
A=np.array([[x+[0]*(n-len(x))for x in v]for v in X],dtype=np.uint16);print(forms,A.shape,A[0,160],A[1,160]);assert (A[-4,:,2]==1125).all() or tok.encode('photo')==A[-4,0,2:3].tolist()
np.savez_compressed('ids.npz',ids=A,keys=keys,forms=forms,perm=perm,sha=hashlib.sha256(Path(s.default_bpe()).read_bytes()).hexdigest())

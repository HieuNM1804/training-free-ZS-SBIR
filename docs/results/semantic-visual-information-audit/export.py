import gzip, hashlib, json, pathlib, re
import torch
from tokenizers import ByteLevelBPETokenizer
def bytes_to_unicode():
 bs=list(range(33,127))+list(range(161,173))+list(range(174,256))
 cs=bs.copy()
 for b in range(256):
  if b not in bs: bs.append(b);cs.append(256+len(cs)-188)
 return dict(zip(bs,map(chr,cs)))

root = pathlib.Path('/kaggle/working/clip-rank')
raw = b''.join((root / str(i)).read_bytes() for i in range(3))
assert hashlib.sha256(raw).hexdigest() == '468cb0bb87291acccc2ee6f8fe1b6b5885e4cb9ffa57fd810f4bc820ee50815d'
merges = gzip.decompress(raw).decode().splitlines()[1:]
vocab = list(bytes_to_unicode().values())
vocab += [k+'</w>' for k in vocab]
vocab += [s.replace(' ', '') for s in merges]
vocab += ['<|startoftext|>', '<|endoftext|>']
assert len(vocab) == 49408
(root/'vocab.json').write_text(json.dumps(dict(zip(vocab,range(len(vocab))))))
(root/'merges.txt').write_text('#version: 0.2\n'+'\n'.join(merges)+'\n')
from functools import lru_cache
import regex
ranks={tuple(s.split()):i for i,s in enumerate(merges)}
vocabids=dict(zip(vocab,range(len(vocab))))
@lru_cache(None)
def bpe(token):
 chars=list(''.join(bytes_to_unicode()[b] for b in token.encode()));chars[-1]+='</w>'
 while len(chars)>1:
  pairs=list(zip(chars,chars[1:]));pair=min(pairs,key=lambda v:ranks.get(v,1e20))
  if pair not in ranks:break
  new=[];i=0
  while i<len(chars):
   if tuple(chars[i:i+2])==pair:new.append(''.join(pair));i+=2
   else:new.append(chars[i]);i+=1
  chars=new
 return [vocabids[c] for c in chars]
def tokenizer(lines):
 return {'input_ids':[[49406]+[i for token in regex.findall(r"'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+",line.lower()) for i in bpe(token)]+[49407] for line in lines]}
pt = pathlib.Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt')
model = torch.jit.load(str(pt),map_location='cuda').eval()
words = json.loads((root/'words.json').read_text())
assert len(words)==601
out = {}
with torch.inference_mode():
 for fmt in ('a drawing of a {}.', 'a photo of the {}.'):
  ids=tokenizer([fmt.format(w) for w in words])['input_ids']
  x=torch.zeros(len(ids),77,dtype=torch.long,device='cuda')
  for i,seq in enumerate(ids): x[i,:len(seq)]=torch.tensor(seq)
  t=torch.cat([model.encode_text(row).float() for row in x.split(96)])
  t=torch.nn.functional.normalize(t,dim=1).double()
  torch.save(t.float().cpu(),root/('drawing.pt' if 'drawing' in fmt else 'photo.pt'))
  t-=t.mean(0)
  s=torch.linalg.svdvals(t)
  out[fmt]={'rank':int(torch.linalg.matrix_rank(t)), 'largest':float(s[0]),'smallest':float(s[-1]),'condition':float(s[0]/s[-1])}
(root/'output.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out))

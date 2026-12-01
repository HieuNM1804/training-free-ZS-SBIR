"""Single frozen text-token readout; no parameter changes or token averaging."""
import re,torch
from torch.nn.functional import normalize

class TokenReadoutEncoder:
 def __init__(self,base,mode,prefix):
  self.base=base;self.mode=mode;self.prefix=prefix
  self.maximum_native_error=0.;self.encoded_sentences=0;self.positions=[]
 def tokens(self,text):
  parts=re.findall(r"'s|'t|'re|'ve|'m|'ll|'d|[a-z]+|[0-9]|[^\sa-z0-9]+",text.lower())
  return [token.id for part in parts for token in self.base.tokenizer.bpe.tokenize(part)]
 @torch.inference_mode()
 def encode(self,sentences):
  if not all(s.startswith(self.prefix) for s in sentences):return self.base.encode(sentences)
  model=self.base.model;states={};output=[]
  def capture(module,args,result):states['hidden']=result
  handle=model.ln_final.register_forward_hook(capture)
  try:
   for lo in range(0,len(sentences),128):
    batch=sentences[lo:lo+128];ids=torch.zeros((len(batch),77),dtype=torch.long);positions=[]
    for i,sentence in enumerate(batch):
     seq=self.tokens(sentence);end=min(len(seq),75)+1
     ids[i,:end+1]=torch.tensor([49406]+seq[:75]+[49407])
     if self.mode=='eot':position=end
     else:
      content=sentence.rstrip(' .!?;:)')
      if self.mode=='head':
       noun=content[len(self.prefix):]
       noun=re.split(r',| \(| with | viewed | seen | standing | such as ',noun,maxsplit=1)[0]
       content=self.prefix+noun
      prefix_tokens=self.tokens(content)
      assert seq[:len(prefix_tokens)]==prefix_tokens
      position=min(len(prefix_tokens),75)
     assert 1<=position<=end
     positions.append(position);self.positions.append({'tokens':end-1,'selected':position})
    ids=ids.cuda();native=normalize(model.encode_text(ids).float(),dim=1)
    selected=states['hidden'][torch.arange(len(ids),device=ids.device),torch.tensor(positions,device=ids.device)]
    projected=normalize((selected@model.text_projection).float(),dim=1)
    if self.mode=='eot':
     error=float((native-projected).abs().max());self.maximum_native_error=max(self.maximum_native_error,error);assert error==0
    output.append(projected);self.encoded_sentences+=len(batch)
  finally:handle.remove()
  return torch.cat(output)

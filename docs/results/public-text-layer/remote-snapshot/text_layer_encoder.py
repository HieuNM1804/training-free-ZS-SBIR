"""Read one frozen text layer with the unchanged final CLIP projection."""
import re,torch
from torch.nn.functional import normalize

class TextLayerEncoder:
 def __init__(self,base,layer,prefix):
  self.base=base;self.layer=layer;self.prefix=prefix
  self.maximum_native_error=0.;self.encoded_sentences=0
 @torch.inference_mode()
 def encode(self,sentences):
  if not all(s.startswith(self.prefix) for s in sentences):return self.base.encode(sentences)
  model=self.base.model;states={};output=[]
  def capture(module,args,result):states['hidden']=result
  hook=model.transformer.resblocks[self.layer-1].register_forward_hook(capture)
  try:
   for lo in range(0,len(sentences),128):
    batch=sentences[lo:lo+128];ids=torch.zeros((len(batch),77),dtype=torch.long)
    for i,s in enumerate(batch):
     parts=re.findall(r"'s|'t|'re|'ve|'m|'ll|'d|[a-z]+|[0-9]|[^\sa-z0-9]+",s.lower())
     seq=[token.id for part in parts for token in self.base.tokenizer.bpe.tokenize(part)]
     ids[i,:min(len(seq),75)+2]=torch.tensor([49406]+seq[:75]+[49407])
    ids=ids.cuda();native=normalize(model.encode_text(ids).float(),dim=1)
    hidden=model.ln_final(states['hidden'].permute(1,0,2))
    projected=normalize((hidden[torch.arange(len(ids),device=ids.device),ids.argmax(1)]@model.text_projection).float(),dim=1)
    if self.layer==12:
     error=float((native-projected).abs().max());self.maximum_native_error=max(self.maximum_native_error,error);assert error==0
    output.append(projected);self.encoded_sentences+=len(batch)
  finally:hook.remove()
  return torch.cat(output)

"""One source sentence linking public synonyms; no embedding averaging."""
import copy,torch
from alias_index import aliases
from caption_grammar import find_source_choices
from description_index import ATTRIBUTES
from calibration import transport_bias

def sentence_name(word,style,count):
 other=[w for w in aliases([word],1)[0] if w!=word][:count]
 if not other:return word
 if style=='or':return ' or '.join([word]+other)
 if style=='also':return word+', also known as '+' or '.join(other)
 if style=='parentheses':return word+' ('+', '.join(other)+')'
 raise ValueError(style)

class LexicalSentenceRetrieval:
 @torch.inference_mode()
 def __init__(self,method,gallery,encoder,config,style,count):
  core=method.retrieval
  while not hasattr(core,'index'):core=core.retrieval
  self.core=copy.copy(core);self.core.index=copy.copy(core.index);c=config.retrieval
  names=core.metadata.get('source_names')
  if names is None:
   prefix,suffix=c.source_prompt.split('{}')
   names=[r['selected'][len(prefix):-len(suffix)] for r in find_source_choices(method.metadata)]
  phrases=[sentence_name(w,style,count) for w in names]
  self.core.index.source=encoder.encode([c.source_prompt.format(w) for w in phrases])
  if c.correction_domain=='source':
   evidence=gallery@self.core.index.source.T
   if c.correction_kind=='median':
    center=evidence.median(0).values;bias=-(center-center.mean())
   else:bias,_=transport_bias(evidence,c.correction_temperature)
   self.core.index.query_bias=c.correction_strength*bias
  if hasattr(core,'source'):
   self.core.source=encoder.encode([c.source_prompt.format(w).rstrip('.')+a+'.' for w in phrases for a in ATTRIBUTES]).reshape(len(names),len(ATTRIBUTES),-1)
   self.core.source[:,0]=self.core.index.source
  self.metadata={'style':style,'count':count,'source_phrases':phrases,'base':method.metadata}
 @torch.inference_mode()
 def score(self,query):return self.core.score(query)

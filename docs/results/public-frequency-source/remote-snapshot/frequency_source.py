"""Public lexical frequency selects sketch-side abstraction without labels."""
import copy,torch
from nltk.corpus import wordnet as wn
from caption_grammar import find_source_choices
from description_index import ATTRIBUTES
from calibration import transport_bias

def common_phrase(word,minimum_count,levels):
 nodes=wn.synsets(word.replace(' ','_'),pos=wn.NOUN)[:1];visited=set()
 for depth in range(levels+1):
  candidates=[];parents=[]
  for node in nodes:
   if node in visited:continue
   visited.add(node)
   for lemma in node.lemmas():
    text=lemma.name().replace('_',' ')
    if text.isascii():candidates.append((lemma.count(),text))
   parents.extend(p for p in node.hypernyms() if p.min_depth()>=3)
  candidates.sort(key=lambda item:(-item[0],len(item[1]),item[1]))
  if candidates and candidates[0][0]>=minimum_count:
   return candidates[0][1],{'depth':depth,'count':candidates[0][0]}
  nodes=sorted(parents,key=lambda node:node.name())
 return word,{'depth':0,'count':None,'fallback':True}

class FrequencySourceRetrieval:
 @torch.inference_mode()
 def __init__(self,method,gallery,encoder,config,minimum_count,levels):
  core=method.retrieval
  while not hasattr(core,'index'):core=core.retrieval
  self.core=copy.copy(core);self.core.index=copy.copy(core.index);c=config.retrieval
  names=core.metadata.get('source_names')
  if names is None:
   prefix,suffix=c.source_prompt.split('{}')
   names=[r['selected'][len(prefix):-len(suffix)] for r in find_source_choices(method.metadata)]
  changed=[common_phrase(w,minimum_count,levels) for w in names]
  phrases=[item[0] for item in changed]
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
  self.metadata={'minimum_count':minimum_count,'levels':levels,'original':names,'selected':changed,'base':method.metadata}
 @torch.inference_mode()
 def score(self,query):return self.core.score(query)

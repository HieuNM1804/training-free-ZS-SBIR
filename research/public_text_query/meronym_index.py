"""Public WordNet part descriptions; frozen weights and independent queries."""
import copy,torch
from nltk.corpus import wordnet as wn
from caption_grammar import find_source_choices
from relation_index import relation_phrase
from description_index import ATTRIBUTES
from calibration import transport_bias

def part_phrase(word,depth):
 nodes=wn.synsets(word.replace(' ','_'),pos=wn.NOUN)[:1];parts=[];visited=set()
 for _ in range(depth+1):
  parents=[]
  for node in nodes:
   if node in visited:continue
   visited.add(node)
   for part in sorted(node.part_meronyms(),key=lambda p:p.name()):
    name=part.lemma_names()[0].replace('_',' ')
    if name.isascii() and name not in parts:parts.append(name)
   parents+=sorted(node.hypernyms(),key=lambda p:p.name())
  nodes=parents
 return word if not parts else word+' with '+', '.join(parts[:3])

class MeronymRetrieval:
 @torch.inference_mode()
 def __init__(self,method,gallery,encoder,config,depth,domain):
  core=method.retrieval
  while not hasattr(core,'index'):core=core.retrieval
  self.core=copy.copy(core);self.core.index=copy.copy(core.index);c=config.retrieval
  names=core.metadata.get('source_names')
  if names is None:
   prefix,suffix=c.source_prompt.split('{}')
   names=[r['selected'][len(prefix):-len(suffix)] for r in find_source_choices(method.metadata)]
  source=[part_phrase(w,depth) for w in names]
  target=[part_phrase(relation_phrase(w,config.relation_depth,config.relation_style),depth) for w in core.index.words]
  target=[relation_phrase(w,config.relation_depth,config.relation_style)+part_phrase(w,depth)[len(w):] for w in core.index.words]
  if domain in ['source','both']:
   self.core.index.source=encoder.encode([c.source_prompt.format(w) for w in source])
   if c.correction_domain=='source':
    evidence=gallery@self.core.index.source.T
    if c.correction_kind=='median':
     center=evidence.median(0).values;bias=-(center-center.mean())
    else:bias,_=transport_bias(evidence,c.correction_temperature)
    self.core.index.query_bias=c.correction_strength*bias
   if hasattr(core,'source'):
    self.core.source=encoder.encode([c.source_prompt.format(w).rstrip('.')+a+'.' for w in source for a in ATTRIBUTES]).reshape(len(names),len(ATTRIBUTES),-1)
    self.core.source[:,0]=self.core.index.source
  if domain in ['target','both']:
   bank=encoder.encode([c.target_prompt.format(w) for w in target])
   evidence=(c.photo_scale*(gallery@bank.T)).log_softmax(1);self.core.index.photo_evidence=evidence
   if hasattr(core,'table'):
    bank=encoder.encode([c.target_prompt.format(w).rstrip('.')+a+'.' for w in target for a in ATTRIBUTES])
    raw=(gallery@bank.T).reshape(len(gallery),len(names),len(ATTRIBUTES))
    self.core.table=(c.photo_scale*raw).log_softmax(1);self.core.table[:,:,0]=evidence
  self.metadata={'depth':depth,'domain':domain,'source_phrases':source,'target_phrases':target,'base':method.metadata}
 @torch.inference_mode()
 def score(self,query):return self.core.score(query)

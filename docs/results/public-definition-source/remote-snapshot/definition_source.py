"""Public definition-only source sentences, with no target annotation input."""
import copy,torch
from types import SimpleNamespace
from nltk.corpus import wordnet as wn
from description_index import ATTRIBUTES
from frozen_index import FrozenPublicTextRetrieval
from calibration import transport_bias

class DefinitionSourceRetrieval:
 @torch.inference_mode()
 def __init__(self,method,gallery,encoder,config,mode):
  core=method.retrieval
  while not hasattr(core,'index'):core=core.retrieval if hasattr(core,'retrieval') else core.core
  self.core=copy.copy(core);self.core.index=copy.copy(core.index);c=config.retrieval
  self.core.index.project=FrozenPublicTextRetrieval.project.__get__(self.core.index)
  groups=[]
  for word in core.index.words:
   senses=wn.synsets(word.replace(' ','_'),pos=wn.NOUN)
   if mode=='parent' and senses:senses=sorted(senses[0].hypernyms(),key=lambda x:x.name())
   phrases=[s.definition() for s in senses[:3 if mode=='selected' else 1]]
   if mode=='clause':phrases=[p.split(';')[0] for p in phrases]
   groups.append([p for p in phrases if p.isascii()] or [word])
  bank=encoder.encode([c.source_prompt.format(p) for group in groups for p in group])
  assignment=core.index.photo_evidence.argmax(1);phrases=[];vectors=[]
  for i,(part,group) in enumerate(zip(bank.split([len(x) for x in groups]),groups)):
   choice=0;positive=assignment==i
   if len(group)>1 and positive.any() and (~positive).any():
    scores=gallery@part.T;neg=scores[~positive].T.contiguous().sort(1).values;pos=scores[positive].T.contiguous()
    auc=(torch.searchsorted(neg,pos,right=False)+torch.searchsorted(neg,pos,right=True)).float().mean(1);choice=int(auc.argmax())
   phrases.append(group[choice]);vectors.append(part[choice])
  self.core.index.source=torch.stack(vectors)
  if c.correction_domain=='source':
   evidence=gallery@self.core.index.source.T
   if c.correction_kind=='median':
    center=evidence.median(0).values;bias=-(center-center.mean())
   else:bias,_=transport_bias(evidence,c.correction_temperature)
   self.core.index.query_bias=c.correction_strength*bias
  if hasattr(core,'source'):
   self.core.source=encoder.encode([c.source_prompt.format(p).rstrip('.')+a+'.' for p in phrases for a in ATTRIBUTES]).reshape(len(phrases),len(ATTRIBUTES),-1)
   self.core.source[:,0]=self.core.index.source
  self.metadata={'mode':mode,'source_phrases':phrases,'base':method.metadata}
  if config.tree_depth:
   from tree_decoder import TreeTextRetrieval
   self.core=TreeTextRetrieval(SimpleNamespace(retrieval=self.core,metadata=self.metadata),gallery,encoder,config,config.tree_depth)
 @torch.inference_mode()
 def score(self,query):return self.core.score(query)

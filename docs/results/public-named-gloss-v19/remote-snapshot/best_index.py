"""Frozen public-text index: benchmark labels never enter construction or scoring."""
from dataclasses import dataclass,asdict
import torch
from frozen_index import FrozenPublicTextRetrieval
from lexical_filter import public_lexical_indices
from calibration import transport_bias
from alias_index import aliases

@dataclass(frozen=True)
class Configuration:
 size:int=32
 pool:int=512
 lexical_filter:str='physical'
 source_prompt:str='a rough sketch of a {}.'
 target_prompt:str='a photo of the {}.'
 correction_domain:str='source'
 correction_kind:str='median'
 correction_temperature:float=.05
 correction_strength:float=.5
 photo_scale:float=100.
 hypotheses:int=16
 query_prior:float=2.
 target_alias_senses:int=0
 coverage_scale:float=70.

class PublicRetrieval:
 @torch.inference_mode()
 def __init__(self,gallery,public_words,drawing_bank,photo_bank,encoder,configuration):
  c=configuration
  eligible=public_lexical_indices(public_words,c.lexical_filter)
  words=[public_words[i] for i in eligible]
  drawing=drawing_bank[eligible];photo=photo_bank[eligible]
  base=FrozenPublicTextRetrieval(gallery,words,drawing,photo,drawing,size=c.size,pool=c.pool,coverage_scale=c.coverage_scale,bias_strength=0.,hypotheses=c.hypotheses,query_prior=c.query_prior)
  base.source=encoder.encode([c.source_prompt.format(w) for w in base.words])
  evidence=gallery@(base.source if c.correction_domain=='source' else photo[base.indices]).T
  if c.correction_kind=='median':
   center=evidence.median(0).values;correction=-(center-center.mean())
  elif c.correction_kind=='transport':correction,_=transport_bias(evidence,c.correction_temperature)
  else:raise ValueError(c.correction_kind)
  base.query_bias=c.correction_strength*correction
  groups=aliases(base.words,c.target_alias_senses) if c.target_alias_senses else [[w] for w in base.words]
  text=[c.target_prompt.format(w) for group in groups for w in group]
  target=encoder.encode(text);scores=gallery@target.T
  if c.target_alias_senses:scores=torch.stack([x.amax(1) for x in scores.split([len(x) for x in groups],dim=1)],dim=1)
  base.photo_evidence=(c.photo_scale*scores).log_softmax(1)
  self.index=base
  self.metadata={'configuration':asdict(c),'selected_public_words':base.words,'alias_groups':groups,'target_queries':text,'eligible_public_words':len(words),'target_names_used':False,'query_independent':True}
 @torch.inference_mode()
 def score(self,query):return self.index.score(query)

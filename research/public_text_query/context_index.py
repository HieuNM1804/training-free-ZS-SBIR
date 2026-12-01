"""Public WordNet context attached to frozen concept sentences."""
import copy,torch
from nltk.corpus import wordnet as wn
from alias_index import aliases
from asymmetric_index import parent_word
from calibration import transport_bias

def contextual_word(word,kind):
 if kind=='identity':return word
 if kind=='parent':
  parent=parent_word(word,1)
  return word if parent==word else word+', a kind of '+parent
 senses=wn.synsets(word.replace(' ','_'),pos=wn.NOUN)
 if not senses:return word
 category=senses[0].lexname().split('.')[-1]
 names={'artifact':'object','animal':'animal','plant':'plant','food':'food','person':'person','body':'body part','object':'object'}
 return word+', a type of '+names[category] if category in names else word

class ContextTextRetrieval:
 @torch.inference_mode()
 def __init__(self,base,gallery,encoder,config,source_names,kind,domain):
  self.index=copy.copy(base.index)
  source=[config.source_prompt.format(contextual_word(w,kind)) for w in source_names]
  if domain in ['source','both']:
   self.index.source=encoder.encode(source)
   if config.correction_domain=='source':
    evidence=gallery@self.index.source.T
    if config.correction_kind=='median':
     center=evidence.median(0).values;bias=-(center-center.mean())
    else:bias,_=transport_bias(evidence,config.correction_temperature)
    self.index.query_bias=config.correction_strength*bias
  groups=aliases(self.index.words,config.target_alias_senses) if config.target_alias_senses else [[w] for w in self.index.words]
  target=[config.target_prompt.format(contextual_word(w,kind)) for group in groups for w in group]
  if domain in ['target','both']:
   bank=encoder.encode(target);raw=gallery@bank.T
   raw=torch.stack([x.amax(1) for x in raw.split([len(x) for x in groups],dim=1)],dim=1)
   self.index.photo_evidence=(config.photo_scale*raw).log_softmax(1)
  self.metadata={'kind':kind,'domain':domain,'source_sentences':source,'target_sentences':target,'base':base.metadata}

 @torch.inference_mode()
 def score(self,query):return self.index.score(query)

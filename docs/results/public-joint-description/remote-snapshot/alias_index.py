"""Public WordNet lexical alternatives; no benchmark class strings."""
import unicodedata,torch
from nltk.corpus import wordnet as wn
from sense_index import project
from hypotheses import maximum_text_evidence

def aliases(words,senses=1):
 groups=[]
 for word in words:
  values=[word]
  for synset in wn.synsets(word.replace(' ','_'),pos=wn.NOUN)[:senses]:
   for lemma in synset.lemma_names()[:4]:
    item=unicodedata.normalize('NFKC',lemma.replace('_',' ')).lower()
    if item.isascii() and item not in values:values.append(item)
  groups.append(values)
 return groups

class AliasQueryIndex:
 @torch.inference_mode()
 def __init__(self,base,gallery,encoder,source_template,target_template,photo_scale,senses):
  self.base=base;self.gallery=gallery;self.groups=aliases(base.words,senses)
  self.lengths=[len(x) for x in self.groups]
  flattened=[w for group in self.groups for w in group]
  self.source=encoder.encode([source_template.format(w) for w in flattened])
  self.target=encoder.encode([target_template.format(w) for w in flattened])
  photo=gallery@self.target.T
  self.photo=photo_scale*torch.stack([x.amax(1) for x in photo.split(self.lengths,dim=1)],dim=1)
  self.evidence=self.photo.log_softmax(1)
 @torch.inference_mode()
 def source_scores(self,query):
  values=project(query,self.source)
  return torch.stack([x.amax(1) for x in values.split(self.lengths,dim=1)],dim=1)
 @torch.inference_mode()
 def score(self,query,source_alias=True,target_alias=True):
  scores=(self.source_scores(query)+self.base.query_bias) if source_alias else self.base.project(query)
  evidence=self.evidence if target_alias else self.base.photo_evidence
  return maximum_text_evidence(scores,evidence,self.base.hypotheses,self.base.query_prior)

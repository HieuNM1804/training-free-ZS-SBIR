"""Coarse source and fine target concepts derived entirely from public WordNet."""
import torch
from nltk.corpus import wordnet as wn
from strict_text_index import FixedTextQuery
from lean_projection import project

def public_children(words):
 groups=[]
 for word in words:
  names=[word];senses=wn.synsets(word.replace(' ','_'),pos=wn.NOUN)
  if senses:
   children=sorted(senses[0].hyponyms()+senses[0].instance_hyponyms(),key=lambda s:s.name())
   for child in children:
    text=child.lemma_names()[0].replace('_',' ').lower().strip()
    if text.isascii() and text not in names:names.append(text)
  groups.append(names)
 return groups

class CoarseFineTextQuery(FixedTextQuery):
 def __init__(self,source,target,lengths):
  assert len(source)==len(lengths) and sum(lengths)==len(target)
  self.source=source.double();self.target=target.double();self.lengths=lengths

 @torch.inference_mode()
 def encode_photos(self,photos):
  raw=project(photos,self.target)
  concepts=torch.stack([part.amax(1) for part in raw.split(self.lengths,1)],1)
  return (100*concepts).log_softmax(1)

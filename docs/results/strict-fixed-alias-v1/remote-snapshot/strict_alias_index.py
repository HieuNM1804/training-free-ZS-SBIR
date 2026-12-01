"""Fixed public lexical groups, no gallery-conditioned construction."""
import torch
from nltk.corpus import wordnet as wn
from lean_projection import project
from strict_text_index import FixedTextQuery

def public_aliases(words):
 groups=[]
 for word in words:
  names=[word]
  senses=wn.synsets(word.replace(' ','_'),pos=wn.NOUN)
  if senses:
   for lemma in senses[0].lemmas():
    text=lemma.name().replace('_',' ').lower().strip()
    if text.isascii() and text not in names:names.append(text)
  groups.append(names[:4])
 return groups

class FixedLexicalQuery(FixedTextQuery):
 def __init__(self,source,target,lengths):
  super().__init__(source,target);self.lengths=lengths

 @torch.inference_mode()
 def concept_scores(self,features,bank):
  raw=project(features,bank)
  return torch.stack([part.amax(1) for part in raw.split(self.lengths,1)],1)

 @torch.inference_mode()
 def encode_photos(self,photos):
  return (100*self.concept_scores(photos,self.target)).log_softmax(1)

 @torch.inference_mode()
 def score(self,queries,photo_evidence,k=16):
  if not len(queries):return queries.new_empty((0,len(photo_evidence)))
  values,ids=self.concept_scores(queries,self.source).topk(k,dim=1)
  prior=100*(values-values[:,:1]);rows=[]
  for lo in range(0,len(queries),16):
   table=photo_evidence[:,ids[lo:lo+16]].permute(1,0,2)
   rows.append((table+prior[lo:lo+16,None,:]).amax(2))
  return torch.cat(rows)

"""Single relational photo sentence per public concept or public synonym."""
import copy,torch
from asymmetric_index import parent_word
from alias_index import aliases

def relation_phrase(word,depth,style):
 if depth==0:return word
 parent=parent_word(word,depth)
 if parent==word:return word
 if style=='kind':return word+', a kind of '+parent
 if style=='called':return parent+' called '+word
 if style=='parentheses':return word+' ('+parent+')'
 raise ValueError(style)

class RelationalPhotoRetrieval:
 @torch.inference_mode()
 def __init__(self,base,gallery,encoder,configuration,depth=1,style='kind'):
  self.index=copy.copy(base.index)
  groups=aliases(self.index.words,configuration.target_alias_senses) if configuration.target_alias_senses else [[w] for w in self.index.words]
  sentences=[configuration.target_prompt.format(relation_phrase(w,depth,style)) for group in groups for w in group]
  bank=encoder.encode(sentences)
  raw=gallery@bank.T
  raw=torch.stack([x.amax(1) for x in raw.split([len(group) for group in groups],dim=1)],dim=1)
  self.index.photo_evidence=(configuration.photo_scale*raw).log_softmax(1)
  self.metadata={'depth':depth,'style':style,'target_sentences':sentences,'base':base.metadata}

 @torch.inference_mode()
 def score(self,query):return self.index.score(query)

"""Choose a public source synonym using the relational photo index."""
from dataclasses import asdict
import torch
from relation_index import RelationalPhotoRetrieval,relation_phrase
from selected_text import SelectedTextRetrieval
from description_index import PublicDescriptionRetrieval

class CycleSelectedRetrieval:
 @torch.inference_mode()
 def __init__(self,base,gallery,encoder,config,depth,style,family,mode):
  relational=RelationalPhotoRetrieval(base,gallery,encoder,config,depth,style)
  relational.metadata['configuration']=asdict(config)
  selected=SelectedTextRetrieval(relational,gallery,encoder,mode)
  prefix,suffix=config.source_prompt.split('{}')
  names=[r['selected'][len(prefix):-len(suffix)] for r in selected.metadata['source_choices']]
  self.retrieval=selected
  if family!='identity':
   targets=[relation_phrase(w,depth,style) for w in base.index.words]
   self.retrieval=PublicDescriptionRetrieval(selected,gallery,encoder,config,names,targets)
   self.retrieval.mode=family
  self.metadata={'depth':depth,'style':style,'family':family,'mode':mode,'selection':selected.metadata}

 @torch.inference_mode()
 def score(self,query):return self.retrieval.score(query)

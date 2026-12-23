"""Describe public hierarchy branches with existing public descendant names."""
import copy,torch
from types import SimpleNamespace
from frozen_index import FrozenPublicTextRetrieval
from tree_decoder import TreeTextRetrieval

class ContextTreeRetrieval(TreeTextRetrieval):
 @torch.inference_mode()
 def __init__(self,method,gallery,encoder,config,depth,style,examples=3):
  core=method.retrieval
  while not hasattr(core,'index'):core=core.retrieval if hasattr(core,'retrieval') else core.core
  core=copy.copy(core);core.index=copy.copy(core.index)
  core.index.project=FrozenPublicTextRetrieval.project.__get__(core.index)
  base=SimpleNamespace(retrieval=core,metadata=method.metadata)
  super().__init__(base,gallery,encoder,config,depth)
  phrases=[]
  for node in self.internal:
   parent=self.metadata['nodes'][node]['word']
   descendants=[core.index.words[i] for i,path in enumerate(self.paths) if node in path]
   assert descendants
   names=descendants[:examples]
   text=' or '.join(names)
   if style=='examples':text=parent+' such as '+text
   if style=='word':text=parent
   assert style in ['examples','choices','word']
   phrases.append(text)
  if phrases:
   self.source=encoder.encode([config.retrieval.source_prompt.format(p) for p in phrases])
   center=(gallery@self.source.T).median(0).values
   self.bias=-config.retrieval.correction_strength*(center-center.mean())
  self.metadata.update(branch_phrases=phrases,branch_style=style,max_examples=examples)

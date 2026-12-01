"""Query-selected public meronym captions with one target sentence per concept."""
import torch
from part_lexicon import words_in,parts_of
from relation_index import relation_phrase
from lean_projection import project,project_tree

class PartCaptionRetrieval:
 @torch.inference_mode()
 def __init__(self,base,gallery,encoder,configuration,budget):
  self.state=base.retrieval.state;self.configuration=configuration
  c=configuration.retrieval;words=words_in(base.metadata)
  names=[r['selected']['text'] for r in base.metadata['coarsening']['decisions']]
  assert len(words)==len(names)==len(self.state['source'])
  source=[];target=[];self.offsets=[];self.lengths=[];records=[]
  for word,name in zip(words,names):
   parts=['']+[' with '+p for p in parts_of(word,budget)]
   self.offsets.append(len(source));self.lengths.append(len(parts))
   source += [c.source_prompt.format(name).rstrip('.')+p+'.' for p in parts]
   target += [c.target_prompt.format(relation_phrase(word,configuration.relation_depth,configuration.relation_style)).rstrip('.')+p+'.' for p in parts]
   records.append({'word':word,'source':name,'part_clauses':parts})
  self.source=encoder.encode(source).double()
  self.photo=c.photo_scale*(gallery@encoder.encode(target).T)
  self.offsets=torch.tensor(self.offsets,device=gallery.device)
  self.source[self.offsets]=self.state['source']
  self.metadata={'budget':budget,'sentences':records,'target_sentences':target,'one_caption_per_concept_per_query':True}

 @torch.inference_mode()
 def score(self,query):
  s=self.state;n=len(s['source'])
  if not len(query):return query.new_empty((0,len(s['photo'])))
  raw=project(query,self.source)
  choice=torch.stack([x.argmax(1) for x in raw.split(self.lengths,1)],1)+self.offsets
  native=project(query,s['source'],s['bias'])
  if s['tree'] is not None:native=project_tree(query,native,s['tree'])
  values,ids=native.topk(s['hypotheses'],1)
  prior=100*s['query_prior']*(values-values[:,:1]);result=[]
  for lo in range(0,len(query),16):
   evidence=self.photo[:,choice[lo:lo+16]].permute(1,0,2).log_softmax(2)
   selected=evidence.gather(2,ids[lo:lo+16,None,:].expand(-1,len(s['photo']),-1))
   result.append((selected+prior[lo:lo+16,None,:]).amax(2))
  return torch.cat(result)

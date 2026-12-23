"""Per-query lexical decoding inside gallery-supported public equivalence sets."""
import torch
from lean_projection import project,project_tree
from calibration import transport_bias

class EquivalentDecoding:
 @torch.inference_mode()
 def __init__(self,index,study,decisions,encoder,gallery,budget,tolerance,template):
  self.state=index.state;self.budget=budget;groups=[];sentences=[]
  for candidates,scores,decision in zip(study.groups,study.auc,decisions):
   accepted=[r['text'] for r,a in zip(candidates,scores) if float(a)>=float(scores[0])-tolerance]
   names=list(dict.fromkeys([decision['selected']['text']]+accepted))[:budget]
   groups.append(names);sentences.extend([template.format(n) for n in names])
  self.lengths=[len(g) for g in groups];self.bank=encoder.encode(sentences).double()
  if budget==1:self.bank=self.state['source']
  self.bias=self.state['bias']
  if budget>1 and study.config.retrieval.correction_domain=='source':
   scores=self.project(gallery);c=study.config.retrieval
   if c.correction_kind=='median':
    center=scores.median(0).values;bias=-(center-center.mean())
   else:bias,_=transport_bias(scores,c.correction_temperature)
   self.bias=c.correction_strength*bias
  self.metadata={'budget':budget,'accepted_groups':groups,'tolerance':tolerance,
      'template':template,'target_index_unchanged':True,'descriptors_unchanged':True}

 @torch.inference_mode()
 def project(self,query):
  raw=project(query,self.bank)
  return torch.stack([v.amax(1) for v in raw.split(self.lengths,1)],1)

 @torch.inference_mode()
 def score(self,query):
  s=self.state;desc=s['descriptors']
  if not len(query):return query.new_empty((0,len(s['photo'])))
  logits=self.project(query)+self.bias
  if s['tree'] is not None:logits=project_tree(query,logits,s['tree'])
  values,ids=logits.topk(s['hypotheses'],1)
  prior=100*s['query_prior']*(values-values[:,:1]);choices=None
  if desc is not None:
   choices=project(query,desc['source']).reshape(len(query),len(s['source']),desc['count']).argmax(2).gather(1,ids)
  rows=[]
  for lo in range(0,len(query),16):
   if desc is None:table=s['photo'][:,ids[lo:lo+16]].permute(1,0,2)
   else:table=desc['photo'][:,ids[lo:lo+16],choices[lo:lo+16]].permute(1,0,2)
   rows.append((table+prior[lo:lo+16,None,:]).amax(2))
  return torch.cat(rows)

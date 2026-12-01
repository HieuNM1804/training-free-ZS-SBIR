"""Finite single and paired public text hypotheses; no fitting or averaging."""
import torch
from hypotheses import maximum_text_evidence
from calibration import transport_bias
from relation_index import relation_phrase

class PairSentenceRetrieval:
 @torch.inference_mode()
 def __init__(self,method,gallery,encoder,config,conjunction):
  core=method.retrieval
  while not hasattr(core,'index'):core=core.retrieval if hasattr(core,'retrieval') else core.core
  words=core.index.words;c=config.retrieval;self.base_index=core.index
  self.owners=[(i,i) for i in range(len(words))]+[(i,j) for i in range(len(words)) for j in range(i+1,len(words))]
  phrases=[words[i] if i==j else words[i]+' '+conjunction+' '+words[j] for i,j in self.owners]
  self.source=encoder.encode([c.source_prompt.format(w) for w in phrases])
  target=[relation_phrase(words[i],config.relation_depth,config.relation_style) if i==j else phrases[n] for n,(i,j) in enumerate(self.owners)]
  photo=encoder.encode([c.target_prompt.format(w) for w in target])
  self.table=(c.photo_scale*(gallery@photo.T)).log_softmax(1)
  evidence=gallery@(self.source if c.correction_domain=='source' else photo).T
  if c.correction_kind=='median':
   center=evidence.median(0).values;bias=-(center-center.mean())
  else:bias,_=transport_bias(evidence,c.correction_temperature)
  self.bias=c.correction_strength*bias;self.owners=torch.tensor(self.owners,device=gallery.device)
  self.candidates=4;self.hypotheses=4;self.prior=c.query_prior
  self.metadata={'conjunction':conjunction,'phrases':phrases,'photo_phrases':target,'public_words':words,'query_independent':True}
 @torch.inference_mode()
 def score(self,query):
  allowed=self.base_index.project(query).topk(self.candidates,dim=1).indices
  mask=(self.owners[None,:,0,None]==allowed[:,None]).any(2)&(self.owners[None,:,1,None]==allowed[:,None]).any(2)
  result=[]
  for part in query.split(128):
   block=torch.zeros((128,part.shape[1]),device=part.device,dtype=torch.float64);block[:len(part)]=part.double()
   result.append((block@self.source.double().T)[:len(part)].float()+self.bias)
  scores=torch.cat(result).masked_fill(~mask,-torch.inf)
  return maximum_text_evidence(scores,self.table,self.hypotheses,self.prior)

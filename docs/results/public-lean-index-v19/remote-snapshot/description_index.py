"""Independent public concept-description decoding, without prompt averaging."""
import torch

ATTRIBUTES=['',' with a round shape',' with a long narrow shape',' with a curved shape',
 ' with a rectangular shape',' with a triangular shape',' with a symmetrical shape',
 ' with a pointed end',' with a handle',' with wheels',' with wings',' with a tail',
 ' with long legs',' with short legs',' with a long neck',' with a large head',
 ' with branches',' with leaves',' with a flat surface',' with several openings',
 ' viewed from the side',' viewed from the front',' seen from above',' standing upright']

class PublicDescriptionRetrieval:
 @torch.inference_mode()
 def __init__(self,base,gallery,encoder,config,names,target_names=None):
  self.index=base.index;self.mode='identity';self.count=len(names)
  source=[config.source_prompt.format(w).rstrip('.')+a+'.' for w in names for a in ATTRIBUTES]
  target_names=self.index.words if target_names is None else target_names
  assert len(target_names)==self.count
  target=[config.target_prompt.format(w).rstrip('.')+a+'.' for w in target_names for a in ATTRIBUTES]
  self.source=encoder.encode(source).reshape(self.count,len(ATTRIBUTES),-1)
  self.source[:,0]=self.index.source
  target=encoder.encode(target).reshape(self.count,len(ATTRIBUTES),-1)
  raw=(gallery@target.flatten(0,1).T).reshape(len(gallery),self.count,len(ATTRIBUTES))
  self.table=(config.photo_scale*raw).log_softmax(1)
  self.table[:,:,0]=self.index.photo_evidence
  self.metadata={'attributes':ATTRIBUTES,'source_names':names,'target_names':target_names,'public_words':self.index.words,'query_independent':True}

 @torch.inference_mode()
 def score(self,query):
  if self.mode=='identity':return self.index.score(query)
  allowed={'shape':list(range(8)),'parts':[0]+list(range(8,20)),
           'view':[0]+list(range(20,24)),'all':list(range(24))}[self.mode]
  allowed=torch.tensor(allowed,device=query.device)
  bank=self.source[:,allowed].flatten(0,1)
  source=[]
  for part in query.split(128):
   padded=torch.zeros((128,part.shape[1]),device=part.device,dtype=torch.float64);padded[:len(part)]=part.double()
   source.append((padded@bank.double().T)[:len(part)].float().reshape(len(part),self.count,len(allowed)))
  descriptions=allowed[torch.cat(source).argmax(2)]
  concepts=self.index.project(query);prior,ids=concepts.topk(min(self.index.hypotheses,self.count),dim=1)
  prior=100*self.index.query_prior*(prior-prior[:,:1]);desc=descriptions.gather(1,ids)
  result=[]
  for start in range(0,len(query),16):
   chunk=self.table[:,ids[start:start+16],desc[start:start+16]].permute(1,0,2)
   result.append((chunk+prior[start:start+16,None,:]).amax(2))
  return torch.cat(result)

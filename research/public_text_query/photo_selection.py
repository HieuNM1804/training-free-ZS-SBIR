"""Choose one public photo phrase by fixed-gallery rank agreement."""
import copy,torch
from alias_index import aliases
from relation_index import relation_phrase
from description_index import ATTRIBUTES

class SelectedPhotoRetrieval:
 @torch.inference_mode()
 def __init__(self,method,gallery,encoder,configuration,mode):
  core=method.retrieval
  while not hasattr(core,'index'):core=core.retrieval
  self.core=copy.copy(core);self.core.index=copy.copy(core.index)
  c=configuration.retrieval;groups=aliases(core.index.words,3)
  phrases=[]
  for word,group in zip(core.index.words,groups):
   names=group[:6] if mode in ['aliases','both'] else [word]
   settings=[(configuration.relation_depth,configuration.relation_style)]
   if mode in ['relations','both']:settings+=[(d,s) for d in [0,1,2,3] for s in ['kind','called','parentheses']]
   phrases.append(list(dict.fromkeys(relation_phrase(w,d,s) for w in names for d,s in settings)))
  bank=encoder.encode([c.target_prompt.format(w) for group in phrases for w in group])
  assignment=core.index.photo_evidence.argmax(1);selected=[];records=[]
  for concept,(embeddings,group) in enumerate(zip(bank.split([len(x) for x in phrases]),phrases)):
   scores=gallery@embeddings.T;positive=assignment==concept
   if positive.any() and (~positive).any():
    negative=scores[~positive].T.contiguous().sort(dim=1).values
    test=scores[positive].T.contiguous()
    auc=(torch.searchsorted(negative,test,right=False)+torch.searchsorted(negative,test,right=True)).float().mean(1)/(2*negative.shape[1])
    choice=int(auc.argmax())
   else:choice=0;auc=torch.zeros(len(group))
   selected.append(group[choice]);records.append({'selected':group[choice],'candidates':group,'gallery_auc':auc.cpu().tolist()})
  target=encoder.encode([c.target_prompt.format(w) for w in selected])
  evidence=(c.photo_scale*(gallery@target.T)).log_softmax(1)
  self.core.index.photo_evidence=evidence
  if hasattr(core,'table'):
   text=[c.target_prompt.format(w).rstrip('.')+a+'.' for w in selected for a in ATTRIBUTES]
   target=encoder.encode(text)
   raw=(gallery@target.T).reshape(len(gallery),len(selected),len(ATTRIBUTES))
   self.core.table=(c.photo_scale*raw).log_softmax(1);self.core.table[:,:,0]=evidence
  self.metadata={'mode':mode,'photo_choices':records,'base':method.metadata}

 @torch.inference_mode()
 def score(self,query):return self.core.score(query)

"""Select one public dictionary sense using a fixed unlabeled photo gallery."""
import copy,torch
from nltk.corpus import wordnet as wn
from caption_grammar import find_source_choices
from description_index import ATTRIBUTES
from calibration import transport_bias

class SenseSelectedRetrieval:
 @torch.inference_mode()
 def __init__(self,method,gallery,encoder,config,mode):
  core=method.retrieval;names=None;c=config.retrieval
  while True:
   if names is None:names=core.metadata.get('source_phrases',core.metadata.get('source_names'))
   if hasattr(core,'index'):break
   core=core.retrieval if hasattr(core,'retrieval') else core.core
  if names is None:
   prefix,suffix=c.source_prompt.split('{}')
   names=[r['selected'][len(prefix):-len(suffix)] for r in find_source_choices(method.metadata)]
  self.core=copy.copy(core);self.core.index=copy.copy(core.index)
  groups=[]
  for word,original in zip(core.index.words,names):
   phrases=[original]
   for sense in wn.synsets(word.replace(' ','_'),pos=wn.NOUN)[:3]:
    if mode in ['definition','both']:phrases.append(word+', '+sense.definition().split(';')[0])
    if mode in ['hypernym','both']:
     phrases += [word+', a kind of '+p.lemma_names()[0].replace('_',' ') for p in sorted(sense.hypernyms(),key=lambda x:x.name())]
   groups.append(list(dict.fromkeys(p for p in phrases if p.isascii())))
  bank=encoder.encode([c.source_prompt.format(p) for group in groups for p in group])
  assignment=core.index.photo_evidence.argmax(1);chosen=[];records=[];vectors=[]
  for i,(part,phrases) in enumerate(zip(bank.split([len(g) for g in groups]),groups)):
   part[0]=core.index.source[i];positive=assignment==i;choice=0
   if positive.any() and (~positive).any():
    scores=gallery@part.T;neg=scores[~positive].T.contiguous().sort(1).values;pos=scores[positive].T.contiguous()
    auc=(torch.searchsorted(neg,pos,right=False)+torch.searchsorted(neg,pos,right=True)).float().mean(1)/(2*neg.shape[1]);choice=int(auc.argmax())
   chosen.append(phrases[choice]);vectors.append(part[choice]);records.append({'candidates':phrases,'selected':choice})
  self.core.index.source=torch.stack(vectors)
  if c.correction_domain=='source':
   evidence=gallery@self.core.index.source.T
   if c.correction_kind=='median':
    center=evidence.median(0).values;bias=-(center-center.mean())
   else:bias,_=transport_bias(evidence,c.correction_temperature)
   self.core.index.query_bias=c.correction_strength*bias
  if hasattr(core,'source'):
   self.core.source=encoder.encode([c.source_prompt.format(p).rstrip('.')+a+'.' for p in chosen for a in ATTRIBUTES]).reshape(len(names),len(ATTRIBUTES),-1)
   self.core.source[:,0]=self.core.index.source
  self.metadata={'mode':mode,'choices':records,'source_phrases':chosen,'base':method.metadata}
 @torch.inference_mode()
 def score(self,query):return self.core.score(query)

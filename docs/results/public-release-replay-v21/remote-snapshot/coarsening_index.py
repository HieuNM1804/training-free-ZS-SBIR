"""Most general public ancestor retaining unlabeled gallery discrimination."""
import copy,torch
from coarse_lexicon import ancestors
from caption_grammar import find_source_choices
from export_index import export_index
from lean_index import LeanPublicIndex
from description_index import ATTRIBUTES
from calibration import transport_bias

class CoarseningStudy:
 @torch.inference_mode()
 def __init__(self,method,gallery,encoder,config,selection_metric='auc'):
  core=method.retrieval;names=None
  while True:
   if names is None:names=core.metadata.get('source_phrases',core.metadata.get('source_names'))
   if hasattr(core,'index'):break
   core=core.retrieval if hasattr(core,'retrieval') else core.core
  if names is None:
   prefix,suffix=config.retrieval.source_prompt.split('{}')
   selected=find_source_choices(method.metadata)
   if selected is None:names=list(core.index.words)
   else:names=[r['selected'][len(prefix):len(r['selected'])-len(suffix) if suffix else None] for r in selected]
  assert len(names)==len(core.index.words)
  assert selection_metric in ['auc','average_precision']
  self.selection_metric=selection_metric
  self.artifact=export_index(method);self.encoder=encoder;self.gallery=gallery;self.config=config
  self.groups=[[{'text':original,'depth':999,'distance':0,'public_count':0}]+ancestors(word) for word,original in zip(core.index.words,names)]
  phrases=[config.retrieval.source_prompt.format(r['text']) for group in self.groups for r in group]
  self.banks=list(encoder.encode(phrases).split([len(group) for group in self.groups]))
  assignment=core.index.photo_evidence.argmax(1);self.auc=[];self.support=[]
  for i,bank in enumerate(self.banks):
   bank[0]=core.index.source[i]
   positive=assignment==i;self.support.append(int(positive.sum()))
   auc=torch.full((len(bank),),-torch.inf,device=gallery.device)
   if positive.any() and (~positive).any():
    values=gallery@bank.T
    negatives=values[~positive].T.contiguous().sort(1).values
    positives=values[positive].T.contiguous()
    lower=torch.searchsorted(negatives,positives,right=False)
    upper=torch.searchsorted(negatives,positives,right=True)
    auc=(lower+upper).float().mean(1)/(2*negatives.shape[1])
    if selection_metric=='average_precision':
     from public_precision import grouped_average_precision
     auc=grouped_average_precision(values,positive)
   else:auc[0]=0.
   self.auc.append(auc)

 @torch.inference_mode()
 def build(self,tolerance,policy='coarsest'):
  artifact=copy.deepcopy(self.artifact)
  if tolerance is None:return LeanPublicIndex(artifact),{'mode':'identity'}
  assert 0<=tolerance<=.1
  assert policy in ['coarsest','closest','highest_score']
  choices=[];records=[]
  for group,auc,support in zip(self.groups,self.auc,self.support):
   eligible=[i for i in range(1,len(group)) if float(auc[i])>=float(auc[0])-tolerance]
   chosen=eligible[0] if eligible else 0
   if policy=='closest' and eligible:
    chosen=min(eligible,key=lambda i:(group[i]['distance'],-group[i]['depth'],i))
   elif policy=='highest_score':
    chosen=max([0]+eligible,key=lambda i:float(auc[i]))
   assert float(auc[chosen])+tolerance+1e-7>=float(auc[0])
   choices.append(chosen)
   records.append({'original':group[0]['text'],'selected':group[chosen],
    'original_auc':float(auc[0]),'selected_auc':float(auc[chosen]),'gallery_support':support})
  changes=sum(i!=0 for i in choices)
  if changes:
   source=torch.stack([bank[i] for bank,i in zip(self.banks,choices)])
   artifact['source']=source.cpu()
   c=self.config.retrieval
   if c.correction_domain=='source':
    evidence=self.gallery@source.T
    if c.correction_kind=='median':
     center=evidence.median(0).values;bias=-(center-center.mean())
    else:bias,_=transport_bias(evidence,c.correction_temperature)
    artifact['bias']=(c.correction_strength*bias).cpu()
   if artifact['descriptors'] is not None:
    allowed={'shape':list(range(8)),'parts':[0]+list(range(8,20)),
     'view':[0]+list(range(20,24)),'all':list(range(24))}[self.config.description_family]
    phrases=[r['selected']['text'] for r in records]
    sentences=[c.source_prompt.format(w).rstrip('.')+ATTRIBUTES[a]+'.' for w in phrases for a in allowed]
    bank=self.encoder.encode(sentences).reshape(len(phrases),len(allowed),-1)
    bank[:,0]=source
    artifact['descriptors']['source']=bank.flatten(0,1).cpu()
  return LeanPublicIndex(artifact),{'mode':'faithful_ancestor_selection','selection_policy':policy,'selection_metric':self.selection_metric,'score_tolerance':tolerance,
    'changed_concepts':changes,'decisions':records,'query_independent':True}

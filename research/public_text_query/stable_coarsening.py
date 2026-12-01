"""Require public ancestor discrimination to survive every fixed gallery slice."""
import hashlib,torch
from coarsening_index import CoarseningStudy
from public_precision import grouped_average_precision

def gallery_partition(assignment,words,folds,mode='public_word'):
 generator=torch.Generator().manual_seed(137)
 assert mode in ['legacy','public_word']
 partition=torch.empty_like(assignment)
 for group in assignment.unique():
  if mode=='public_word':
   digest=hashlib.sha256(words[int(group)].encode('utf8')).digest()
   generator.manual_seed((int.from_bytes(digest[:8],'little')^137)%(2**63))
  members=(assignment==group).nonzero().flatten()
  shuffled=members[torch.randperm(len(members),generator=generator).to(assignment.device)]
  partition[shuffled]=torch.arange(len(shuffled),device=assignment.device)%folds
 return partition

class StableCoarseningStudy(CoarseningStudy):
 @torch.inference_mode()
 def __init__(self,method,gallery,encoder,config,folds=5,partition_mode='legacy'):
  super().__init__(method,gallery,encoder,config,selection_metric='average_precision')
  assert folds>=2
  core=method.retrieval
  while not hasattr(core,'index'):
   core=core.retrieval if hasattr(core,'retrieval') else core.core
  assignment=core.index.photo_evidence.argmax(1)
  partition=gallery_partition(assignment,core.index.words,folds,partition_mode)
  self.global_scores=self.auc
  self.auc=[];self.slice_records=[]
  for i,bank in enumerate(self.banks):
   positive=assignment==i;values=gallery@bank.T;metrics=[]
   for fold in range(folds):
    mask=partition==fold
    if positive[mask].any() and (~positive[mask]).any():
     metrics.append(grouped_average_precision(values[mask],positive[mask]))
   if len(metrics)==folds:
    stacked=torch.stack(metrics)
    differences=stacked-stacked[:,:1]
    conservative=differences.amin(0)
   else:
    stacked=torch.empty((0,len(bank)),device=gallery.device)
    conservative=torch.full((len(bank),),-torch.inf,device=gallery.device)
    conservative[0]=0.
   self.auc.append(conservative)
   self.slice_records.append(stacked.cpu().tolist())
  self.partition=partition.cpu();self.folds=folds;self.partition_mode=partition_mode

 @torch.inference_mode()
 def build(self,tolerance,policy='coarsest'):
  index,metadata=super().build(tolerance,policy=policy)
  metadata.update(selection_metric='minimum_slice_ap_difference',folds=self.folds,
   partition_seed=137,partition_mode=self.partition_mode,pseudo_group_stratified=True,strict_holdout=False,
   slice_scores=self.slice_records,global_scores=[s.cpu().tolist() for s in self.global_scores])
  return index,metadata

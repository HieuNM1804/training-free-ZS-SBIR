"""Require public ancestor discrimination to survive every fixed gallery slice."""
import torch
from coarsening_index import CoarseningStudy
from public_precision import grouped_average_precision

class StableCoarseningStudy(CoarseningStudy):
 @torch.inference_mode()
 def __init__(self,method,gallery,encoder,config,folds=5):
  super().__init__(method,gallery,encoder,config,selection_metric='average_precision')
  assert folds>=2
  core=method.retrieval
  while not hasattr(core,'index'):
   core=core.retrieval if hasattr(core,'retrieval') else core.core
  assignment=core.index.photo_evidence.argmax(1)
  generator=torch.Generator().manual_seed(137)
  partition=torch.empty(len(gallery),dtype=torch.long,device=gallery.device)
  for group in assignment.unique():
   members=(assignment==group).nonzero().flatten()
   shuffled=members[torch.randperm(len(members),generator=generator).to(gallery.device)]
   partition[shuffled]=torch.arange(len(shuffled),device=gallery.device)%folds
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
  self.partition=partition.cpu();self.folds=folds

 @torch.inference_mode()
 def build(self,tolerance,policy='coarsest'):
  index,metadata=super().build(tolerance,policy=policy)
  metadata.update(selection_metric='minimum_slice_ap_difference',folds=self.folds,
   partition_seed=137,pseudo_group_stratified=True,strict_holdout=False,
   slice_scores=self.slice_records,global_scores=[s.cpu().tolist() for s in self.global_scores])
  return index,metadata

"""Alternative fixed-gallery vocabulary index; independent sketch queries."""
import torch
from inference import PublicTextIndex
from diverse_selection import diverse_order
from calibration import transport_bias
from frozen_index import FrozenPublicTextRetrieval

class DiverseTextRetrieval(FrozenPublicTextRetrieval):
 @torch.inference_mode()
 def __init__(self,gallery,public_words,drawing_bank,photo_bank,query_bank,size=32,pool=2048,quality_power=.25,bias_strength=.5,hypotheses=16,query_prior=2.):
  index=PublicTextIndex(gallery,drawing_bank,photo_bank)
  order,selection=diverse_order(index,size,pool,quality_power)
  self.indices=order;self.words=[public_words[i] for i in order.cpu().tolist()]
  self.source=query_bank[order];photo_scores=index.gallery_logits[:,order]
  bias,diagnostic=transport_bias(photo_scores,.05)
  self.query_bias=bias_strength*bias
  self.photo_evidence=(100*photo_scores).log_softmax(1)
  self.hypotheses=hypotheses;self.query_prior=query_prior
  self.metadata={'size':size,'pool':pool,'quality_power':quality_power,'bias_strength':bias_strength,'hypotheses':hypotheses,'query_prior':query_prior,'selection':selection,'gallery_balance':diagnostic,'target_names_used':False,'query_independent':True}

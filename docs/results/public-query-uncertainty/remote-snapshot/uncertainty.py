"""Independent uncertainty adjustment over public textual hypotheses."""
import math,torch
from hypotheses import maximum_text_evidence
@torch.inference_mode()
def uncertainty_score(index,query,exponent=0.,kind='entropy'):
 scores=index.project(query)
 p=(100*scores).softmax(1)
 if kind=='entropy':confidence=1+(p*p.clamp_min(1e-30).log()).sum(1)/math.log(p.shape[1])
 elif kind=='max':confidence=p.max(1).values
 else:raise ValueError(kind)
 prior=(index.query_prior*confidence.clamp_min(.1).pow(exponent)).clamp(.125,8.)
 return maximum_text_evidence(scores,index.photo_evidence,index.hypotheses,prior[:,None])

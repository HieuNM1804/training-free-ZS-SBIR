"""Query-independent visual evidence conditioned on public text hypotheses."""
import torch
@torch.inference_mode()
def conditional_score(index,query,gallery,source_text,target_text,strength,mode='residual'):
 qs=index.project(query);values,ids=qs.topk(index.hypotheses,dim=1)
 prior=100*index.query_prior*(values-values[:,:1])
 visual=query@gallery.T
 if strength==0:
  from hypotheses import maximum_text_evidence
  return maximum_text_evidence(qs,index.photo_evidence,index.hypotheses,index.query_prior)
 rows=[]
 for i in range(len(query)):
  ix=ids[i];evidence=index.photo_evidence[:,ix]+prior[i]
  if mode=='raw':term=visual[i,:,None]
  elif mode=='residual':
   ds=source_text[ix];ps=target_text[ix]
   qa=(ds@query[i]);gp=gallery@ps.T;gd=gallery@ds.T;qp=ps@query[i];dp=(ds*ps).sum(1)
   term=visual[i,:,None]-qa*gd-gp*qp+qa*gp*dp
  else:raise ValueError(mode)
  rows.append((evidence+strength*term).amax(1))
 return torch.stack(rows)

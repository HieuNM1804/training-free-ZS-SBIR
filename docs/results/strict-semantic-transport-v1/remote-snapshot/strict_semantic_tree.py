"""Text-only ultrametric construction followed by exact tree transport."""
import numpy as np
import torch
from scipy.cluster.hierarchy import linkage
from strict_wasserstein import PublicTreeTransport
from strict_text_index import FixedTextQuery

class SemanticTreeTransport(PublicTreeTransport):
 @torch.inference_mode()
 def __init__(self,source,target,words):
  FixedTextQuery.__init__(self,source,target)
  # Concatenation defines joint source/target text distance; no image enters.
  public=torch.cat([source,target],dim=1).double().cpu().numpy()/np.sqrt(2)
  hierarchy=linkage(public,method='average',metric='euclidean',optimal_ordering=False)
  count=len(words);members={i:[i] for i in range(count)};heights=np.zeros(2*count-1)
  rows=[]
  for step,(left,right,height,size) in enumerate(hierarchy):
   node=count+step;left=int(left);right=int(right);heights[node]=height/2
   for child in [left,right]:
    length=heights[node]-heights[child]
    assert length>=-1e-12
    row=np.zeros(count);row[members[child]]=max(0,length);rows.append(row)
   members[node]=members[left]+members[right]
  self.incidence=torch.tensor(np.stack(rows),device=source.device,dtype=torch.float64)
  assert len(members[2*count-2])==count
  self.metadata={'public_words':count,'edges':len(rows),'metric':'text_ultrametric_tree_W1','gallery_input':False}

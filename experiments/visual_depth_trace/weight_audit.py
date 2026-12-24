"""Checkpoint-only calculation, no data. Project centred isotropic residuals through each OV head."""
import torch as t,json,hashlib
from pathlib import Path
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');t.set_num_threads(1)
h=hashlib.sha256(ck.read_bytes()).hexdigest();assert h=='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
w={k[7:]:v.double() for k,v in t.jit.load(str(ck),map_location='cpu').state_dict().items() if k.startswith('visual.')}
a=w['ln_post.weight'][:,None]*w['proj'];a=a-a.mean(0);out=[]
for i in range(12):
 p=f'transformer.resblocks.{i}.'
 V=w[p+'attn.in_proj_weight'][-768:]*w[p+'ln_1.weight'];V=V-V.mean(1,True)
 O=w[p+'attn.out_proj.weight'];r={}
 for name,Y in [('native',O),('projected',a.T@O)]:
  B=(Y.T.reshape(12,64,-1).transpose(1,2)@V.reshape(12,64,768)).flatten(1)
  G=B@B.T;diag=G.diag().sqrt();C=G/diag[None]/diag[:,None];off=C[t.triu_indices(12,12,1).unbind(0)]
  r[name]=[float(G.sum()/G.trace()),float(off.min()),float(off.median()),float(off.max())]
  if i==11 and name=='projected':r['gram']=G.tolist()
 out.append(r)
print(json.dumps(dict(checkpoint=h,rows=out)))

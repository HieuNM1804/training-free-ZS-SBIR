from pathlib import Path
import hashlib, json
import torch as t
from experiments.one_sketch.paths import prepare,center
t.set_grad_enabled(False);t.set_num_threads(1)
f=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt')
ck=hashlib.sha256(f.read_bytes()).hexdigest();assert ck=='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
s=t.jit.load(str(f),map_location='cpu').state_dict();get=lambda k:s['visual.'+k].float().double()
W=get('transformer.resblocks.11.attn.out_proj.weight');P=get('proj');g=get('ln_post.weight');B=(center(W.T)*g)@P
A,Fake,white,D,N,G,H=prepare(B)
results={}
for name,V,within,null in [('head',A,D,N),('sham',Fake,G,H)]:
 U=t.linalg.solve(within,B);L,s,R=t.linalg.svd(U,full_matrices=False);ref=within@(L@R)
 v=V.float();d=within.float();n=null.float()
 gram=d@d.T;lost=n@n.T;kept=v@v.T
 rel=lambda x,y:float(t.linalg.matrix_norm(x-y)/t.linalg.matrix_norm(y))
 results[name]=dict(relative_fp32_gram=rel(lost+kept,gram),relative_polar64=rel(V,ref),relative_polar32=rel(v.double(),ref),leakage=float(t.linalg.matrix_norm(n@U.float())/t.linalg.matrix_norm(d)),smin=float(s.min()),smax=float(s.max()))
 assert max(results[name][k] for k in ('relative_fp32_gram','relative_polar64','relative_polar32','leakage'))<1e-5
print(json.dumps(dict(ck=ck,stability=results)))
